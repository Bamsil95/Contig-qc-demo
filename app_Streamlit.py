"""AB1 기반 Contig 생성 예측 도구.

실행: python -m streamlit run "app_Streamlit(5).py"
설치(Python 3.12 권장): python -m pip install -r requirements.txt

기본 일곱 조건을 비교한다. 20/10, 30, 30/10, 30/20에서 일부 동점 정렬과 Gap 배치를
한 번 더 확인한다. 결과는 경험적 예측이며 실제 조립 결과나 검증된 성공 확률이 아니다.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from html import escape
from itertools import islice, product

import pandas as pd
import streamlit as st
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

APP_VERSION = "2026.12.17-ab1-v34"
RERUN_RULE_VERSION = "quality-review-v1"
# 재반응 전후 검증 전의 보수적 검토 기준. 성공 확률이나 사내 SOP가 아니다.
RERUN_REFERENCE_FRACTION = 0.80
RERUN_WEAK_FRACTION = 0.50
RERUN_MIN_DIFFERENCES = 3
RERUN_MIN_SUPPORTING_CONDITIONS = 2
MAX_READ_BASES = 5000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_READ_BASES = 50
MIN_Q20_READ_BASES = 50
MIN_OVERLAP_BASES = 30
MIN_GAP_IDENTITY = 90.0
MIN_Q20_MATCHES = 20
MAX_Q20_CONFLICT_RATE = 0.02
PRIMARY_OVERLAP_SCORES = (2, -3, -5, -1)
CONSERVATIVE_OVERLAP_SCORES = (1, -2, -4, -3)
# 20/10 동점 비교의 계산 상한. 전체 확인이 불가능하면 기존 판정을 유지한다.
MAX_QT20_10_TIED_ALIGNMENTS = 8192
MAX_QT20_10_TIED_READ_POSITIONS = 2_500_000
# 20/10·30에서 한 방향에 치우친 Gap을 확인한다. 전체 경로를 검사할 수 있을 때만 적용한다.
MIN_RECURRING_Q20_SITES = 5
# 30 단독에서만 적용하는 비대칭 기준. 반대쪽 한 곳도 모든 배치에서 Q30이어야 한다.
QT30_RECURRENT_Q20_SITES = 4
QT30_MIN_RECURRENT_Q30_SITES = 3
MAX_TIED_GAP_PATH_SEGMENTS = 1_000_000
# QT 30의 두 검사창에서 원본 F/R 위치가 같은 독립 구간만 센다.
MIN_SHARED_QT30_GAPS = 3
MIN_SHARED_QT30_STRONG_GAPS = 2
MAX_Q20_JUNCTION = 10
MAX_GAP_RUN = 5
CONFLICT_CLUSTER_COLUMNS = 100
MIN_CLUSTER_Q20_CONFLICTS = 5
# 실제 조립 출력과 추가 대조가 필요한 검증용 보정 기준.
MIN_BIDIRECTIONAL_GAP_REGIONS = 2
MIN_GAP_PAIR_OUTER_Q20 = 10
MAX_SHORT_GAP_PAIR_BASES = 100
MIN_MIXED_GAP_Q20_RUN = 30
TERMINAL_GAP_COLUMNS = 10
LOW_QUALITY_END_COLUMNS = 12
MAX_CORE_TRIM_COLUMNS = 5
MAX_END_EXTENSION_Q20_MATCHES = 1
CORE_CONFLICT_QUALITY_LIMIT = 30
# 2026-10-20 실제 ACE 대조에서 확인한 짧은 겹침의 제한적 허용 범위.
# Gap 지지 Q<10인 불안정한 말단 및 Q30 이상 충돌은 이 보정에서 제외한다.
SHORT_GAP_MIN_SUPPORT_Q = 10
SHORT_GAP_MAX_SUPPORT_Q = 30  # exclusive
MAX_SHORT_LOW_Q_JUNCTION = 5
# 같은 염기 반복 안의 동점 Gap 배치와 짧은 말단 제외를 함께 확인한다.
MIN_CLIPPED_CORE_Q20_MATCHES = 30
# 짧은 연결에서 반복되는 같은 방향 단염기 Gap과 Q20 염기 차이의 동반 검사.
MIN_PERSISTENT_SHORT_GAP_REGIONS = 3
MAX_TIED_CORE_ALIGNMENTS = 16
# 짧은 Gap 쌍의 내부 연속 지지만으로 배제하지 않기 위한 제한적 바깥 지지.
# 실제 ACE와 대조한 경험적 범위이며 새로운 샘플의 성공 확률이 아니다.
MIN_FLANKED_GAP_Q20_ANCHOR = 5
# 모든 동점 배치에서 Q10 지지가 유지되는 혼합 품질 Gap 쌍의 경험적 하한.
MIN_VARIABLE_GAP_OUTER_Q20 = 3
MIN_PERSISTENT_TERMINAL_GAP_REGIONS = 3
# 같은 read 구간에서 반대 방향 Gap 쌍이 가린 강한 염기 차이를 확인한다.
MIN_COMPENSATING_Q30_MISMATCHES = 2
# 반복 염기의 동점 배치가 과도하면 일부만 골라 예외를 적용하지 않는다.
MAX_EQUIVALENT_GAP_PLACEMENTS = 512
INTERNAL_REVIEW_MIN_JUNCTION_Q20 = 100
INTERNAL_REVIEW_MAX_Q20_FRACTION = 0.20
# 긴 겹침의 다수가 Q20 미만일 때만 사용하는 경험적 보정.
# 전체 판정 기준을 낮추지 않고, 강한 품질 충돌과 연결 위치를 별도로 검사한다.
LONG_OVERLAP_MIN_IDENTITY = 70.0
LONG_OVERLAP_MIN_SCORE = 100.0
LONG_OVERLAP_MIN_Q20_MATCHES = 10
LONG_OVERLAP_MAX_Q20_FRACTION = 0.5
LONG_OVERLAP_MAX_Q30_CONFLICTS = 2
LONG_OVERLAP_MAX_JUNCTION = 50
LONG_OVERLAP_MAX_Q20_JUNCTION = 20


@dataclass(frozen=True)
class Condition:
    label: str
    qt: int
    new_qt_enabled: bool
    window_size: int | None
    second_qt_enabled: bool = False

    def __post_init__(self):
        if not 1 <= self.qt <= 60:
            raise ValueError("QT는 1~60 사이여야 합니다.")
        if self.new_qt_enabled:
            if type(self.window_size) is not int or self.window_size < 1:
                raise ValueError("양의 정수 Window size가 필요합니다.")
        elif self.window_size is not None:
            raise ValueError("사용하지 않는 Window size가 지정되었습니다.")


CONDITIONS = (
    Condition("16", 16, False, None),
    Condition("20", 20, False, None),
    Condition("20/10", 20, True, 10),
    Condition("30", 30, False, None),
    Condition("30/10", 30, True, 10),
    Condition("30/20", 30, True, 20),
    Condition("10", 10, False, None),
)


@dataclass(frozen=True)
class Read:
    name: str
    sequence: str
    qualities: tuple[int, ...]
    file_name: str = ""
    source_sha256: str = ""

    def __post_init__(self):
        if not self.name or re.search(r"\s", self.name):
            raise ValueError("Read ID는 공백 없는 문자열이어야 합니다.")
        if len(self.sequence) > MAX_READ_BASES:
            raise ValueError(f"Read당 {MAX_READ_BASES:,} bp 이하의 파일을 지원합니다.")
        if len(self.qualities) != len(self.sequence):
            raise ValueError("서열과 Quality 길이가 다릅니다.")
        if any(type(q) is not int or not 0 <= q <= 99 for q in self.qualities):
            raise ValueError("Quality에는 0~99의 정수만 사용할 수 있습니다.")
        if set(self.sequence.upper()) - set("ACGTRYSWKMBDHVNX"):
            raise ValueError("DNA 서열에 지원하지 않는 문자가 있습니다.")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_ab1(data: bytes, filename: str, read_id: str) -> Read:
    if not filename.lower().endswith(".ab1") or not data.startswith(b"ABIF"):
        raise ValueError("올바른 AB1 파일을 업로드해 주세요.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("AB1 파일이 20 MiB를 초과합니다.")
    try:
        record = SeqIO.read(io.BytesIO(data), "abi")
    except (ValueError, IndexError, KeyError, OSError, EOFError, struct.error) as exc:
        raise ValueError(f"{filename}: AB1 파일을 읽을 수 없습니다.") from exc
    qualities = record.letter_annotations.get("phred_quality")
    if qualities is None:
        raise ValueError(f"{filename}: 염기별 Quality가 없습니다.")
    if not record.seq:
        raise ValueError(f"{filename}: 분석할 염기가 없습니다.")
    return Read(read_id, str(record.seq).upper(), tuple(qualities), filename, sha256(data))


def trim_read(read: Read, condition: Condition):
    """원본 AB1과 실제 출력의 대응에서 복원한 전처리 규칙.

    기본 QT: 양 끝에서 폭 10의 비중첩 구간을 검사한다. 뒤쪽 검사창은
    현재 염기를 포함하고, 확인된 오른쪽 좌표를 slice의 배타적 끝으로 쓴다.
    New QT: QT 이상 염기가 75% 이상인 첫 window에서 시작하고, 그 이후
    window 평균 Q가 QT 미만이 되는 첫 위치에서 끝낸다. 내부를 이어붙이지 않는다.

    제공된 16개 read 출력과 서열 전체가 일치한 복원 규칙이며, 미제공 조건까지
    원래 구현과 동일하다고 보증하지 않는다. 파일명·서열 정답 조회는 사용하지 않는다.
    """
    if condition.second_qt_enabled:
        raise ValueError("지원하지 않는 추가 trimming 설정입니다.")
    n = len(read.sequence)
    q = read.qualities
    if condition.new_qt_enabled:
        width = condition.window_size
        start = next((i for i in range(n - width + 1)
                      if 4 * sum(value >= condition.qt for value in q[i:i + width]) >= 3 * width), n)
        end = next((i for i in range(start, n - width + 1)
                    if sum(q[i:i + width]) < condition.qt * width), n)
    else:
        width = 10
        start = next((i for i in range(0, n - width + 1, width)
                      if sum(q[i:i + width]) >= condition.qt * width), n)
        end = next((i for i in range(n - 1, width - 2, -width)
                    if sum(q[i - width + 1:i + 1]) >= condition.qt * width), 0)
    if start >= end:
        start = end = 0
    trimmed = Read(read.name, read.sequence[start:end], read.qualities[start:end],
                   read.file_name, read.source_sha256)
    return trimmed, {
        "read": read.name,
        "start_1based": start + 1 if end > start else None,
        "end_1based": end if end > start else None,
        "original_bases": n,
        "retained_bases": end - start,
    }


def normalize_sequence(sequence):
    return "".join(base if base in "ACGT" else "N" for base in sequence.upper())


def usable_quality_bases(read: Read):
    """절단 후 Q20 이상인 A/C/G/T의 수. 연속 구간 길이와는 다르다."""
    return sum(base in "ACGT" and quality >= 20
               for base, quality in zip(read.sequence.upper(), read.qualities))


def supported_gap_regions(events):
    """같은 방향의 연속 gap을 한 구간으로 묶고 Q20 지지를 확인한다.

    정렬의 F/R gap 위치를 뜻하며 실제 변이나 오류가 난 read를 확정하지 않는다.
    구간 안의 저품질 염기가 하나의 gap을 여러 구간으로 나누지 않도록 한다.
    """
    counts = {"F": 0, "R": 0}
    previous_kind, previous_column, supported = None, None, False
    for event in events:
        kind, column = event["kind"], event["column"]
        if kind not in ("F Gap", "R Gap"):
            previous_kind, previous_column, supported = None, None, False
            continue
        if kind != previous_kind or column != previous_column + 1:
            supported = False
        if event["support_q"] >= 20 and not supported:
            counts[kind[0]] += 1
            supported = True
        previous_kind, previous_column = kind, column
    return counts


def gap_outer_q20_anchors(events, q20_agreements):
    """첫 gap 바로 앞과 마지막 gap 바로 뒤의 연속 Q20 일치 길이.

    정렬 양끝 방향으로 센다. 내부 일치나 떨어진 일치를 합산하지 않으며,
    한쪽이라도 Q20 미만이거나 gap·불일치인 열에서 중단한다.
    """
    positions = [e["column"] - 1 for e in events if e["kind"] in ("F Gap", "R Gap")]
    anchors = {"left": 0, "right": 0}
    if not positions:
        return anchors
    for side, columns in (
        ("left", range(min(positions) - 1, -1, -1)),
        ("right", range(max(positions) + 1, len(q20_agreements))),
    ):
        for column in columns:
            if not q20_agreements[column]:
                break
            anchors[side] += 1
    return anchors


def opposing_gap_pair_evidence(events, q20_agreements):
    """반대 방향 단염기 gap 두 개 사이의 품질 지지를 요약한다.

    Q20 미만 gap도 구조상 차이로 유지한다. 연속 지지는 두 gap 사이만 세며,
    떨어진 일치 구간, gap 바깥쪽 일치, 한쪽만 높은 품질은 합산하지 않는다.
    """
    gaps = [e for e in events if e["kind"] in ("F Gap", "R Gap")]
    if len(gaps) != 2 or {e["kind"] for e in gaps} != {"F Gap", "R Gap"}:
        return None
    left, right = sorted(e["column"] - 1 for e in gaps)
    if right - left <= 1:
        return None
    longest = current = 0
    for agreement in q20_agreements[left + 1:right]:
        current = current + 1 if agreement else 0
        longest = max(longest, current)
    return {"q20_gap_count": sum(e["support_q"] >= 20 for e in gaps),
            "between_columns": right - left - 1, "between_q20_run": longest}


def persistent_weak_terminal_gap(overlap):
    """보수적 비교에도 남는 반대 방향 Gap 쌍의 약한 말단 지지를 확인한다.

    짧은 연결에 Q20 이상 Gap 하나와 Q20 미만 Gap 하나가 함께 있고,
    같은 read 좌표의 두 Gap이 보수적 정렬에도 유지되는 경우만 검사한다.
    저품질 Gap 바깥의 짧은 말단에서 연속 Q20 지지가 부족한 패턴이다.
    실제 출력 비교를 근거로 기존 길이·말단·연속 지지 범위를 재사용한
    경험적 보정이며 실제 조립기의 내부 판정 규칙을 재현한 것은 아니다.
    """
    if not overlap or overlap["paired_bases"] > MAX_SHORT_GAP_PAIR_BASES:
        return None
    pair, core = overlap.get("opposing_gap_pair"), overlap.get("core_alignment")
    if (not pair or pair["q20_gap_count"] != 1 or not core
            or overlap["connection"] not in ("F → R", "R → F")
            or core["connection"] != overlap["connection"]
            or core["reverse_orientation"] != overlap["reverse_orientation"]):
        return None
    core_pair = core.get("opposing_gap_pair")
    if not core_pair or core_pair["q20_gap_count"] != 1:
        return None
    gaps = [e for e in core["events"] if e["kind"] in ("F Gap", "R Gap")]
    original = [e for e in overlap["events"] if e["kind"] in ("F Gap", "R Gap")]
    def signature(event):
        return tuple(event[key] for key in ("kind", "f_position", "r_position", "support_q"))

    if sorted(map(signature, gaps)) != sorted(map(signature, original)):
        return None
    low = next(e for e in gaps if e["support_q"] < 20)
    left = low["column"] == min(e["column"] for e in gaps)
    outer_columns = low["column"] - 1 if left else len(core["markers"]) - low["column"]
    anchor = core["gap_outer_q20_anchors"]["left" if left else "right"]
    if outer_columns > LOW_QUALITY_END_COLUMNS or anchor >= MIN_GAP_PAIR_OUTER_Q20:
        return None
    return {"low_gap_support_q": low["support_q"], "low_gap_core_column": low["column"],
            "outer_columns": outer_columns, "outer_q20_run": anchor,
            "between_q20_run": core_pair["between_q20_run"],
            "core_paired_bases": core["paired_bases"], "core_gaps": core["gaps"]}


def short_gap_pair_reasons(overlap):
    """짧은 연결에서 저품질 gap을 포함한 반대 방향 쌍을 검토한다.

    제공된 실측 사례에 근거한 보정이며 일반적인 조립 기준은 아니다.
    단일 gap, 같은 방향 gap, 긴 겹침과 포함 정렬에는 이 보정을 적용하지 않는다.
    """
    pair = overlap.get("opposing_gap_pair")
    if (pair is None or overlap["paired_bases"] > MAX_SHORT_GAP_PAIR_BASES
            or overlap["connection"] not in ("F → R", "R → F")):
        return []
    if pair["q20_gap_count"] == 0 and overlap["junction_unaligned"] > 0:
        return ["짧은 겹침에 서로 반대 방향의 저품질 Gap 두 개가 있고, "
                f"연결 끝에 미정렬 염기 {overlap['junction_unaligned']} bp가 남아 있습니다 "
                "(검증용 보정)."]
    if pair["q20_gap_count"] == 1 and pair["between_q20_run"] < MIN_MIXED_GAP_Q20_RUN:
        return ["짧은 겹침에 Q20 이상 Gap과 저품질 Gap이 반대 방향으로 있으며, "
                f"두 Gap 사이의 연속 Q20 일치가 {pair['between_q20_run']} bp로 "
                f"기준 {MIN_MIXED_GAP_Q20_RUN} bp 미만입니다 (검증용 보정)."]
    terminal = persistent_weak_terminal_gap(overlap)
    if terminal:
        return ["보수적 비교에도 Q20 이상 Gap과 저품질 Gap이 반대 방향으로 남습니다. "
                f"저품질 Gap의 지지 Q는 {terminal['low_gap_support_q']}이고, "
                f"그 바깥 말단 {terminal['outer_columns']}개 정렬 열에서 연속 Q20 일치는 "
                f"{terminal['outer_q20_run']} bp로 기준 {MIN_GAP_PAIR_OUTER_Q20} bp 미만입니다 "
                "(검증용 보정)."]
    return []


def conflict_cluster(events, alignment_columns):
    """겹침 내부에서 Q20 충돌이 가장 많이 모인 구간을 찾는다.

    폭은 gap을 포함한 정렬 열 수다. QT의 전처리 창과는 별개이며,
    짧은 정렬에서는 정렬 전체를 사용한다. 위치는 1부터 시작한다.
    """
    width = min(CONFLICT_CLUSTER_COLUMNS, alignment_columns)
    positions = [event["column"] for event in events if event["support_q"] >= 20]
    best_count, best_start, left = 0, None, 0
    for right, position in enumerate(positions):
        while position - positions[left] >= width:
            left += 1
        count = right - left + 1
        if count > best_count:
            best_count = count
            best_start = min(positions[left], alignment_columns - width + 1)
    return {"count": best_count, "window_columns": width,
            "start_column": best_start,
            "end_column": best_start + width - 1 if best_start is not None else None}


def equivalent_single_gap_support(alignment, fseq, rseq, fq, rq):
    """일치하는 동일 염기 안에서 한 칸 Gap을 옮긴 동점 배치의 Q 범위.

    원래 정렬·서열·Q는 유지한다. 맞는 염기와 단염기 Gap의 위치만 교환하며,
    불일치·다른 염기·다른 Gap을 넘어 이동하지 않는다. 가능한 위치가 여럿인
    경우 처음 반환된 정렬의 높은 Q만으로 강한 충돌을 확정하지 않기 위한 근거다.
    """
    a,b = str(alignment[0]),str(alignment[1])
    fc,rc = map(int, alignment.coordinates[:,0])
    evidence = []
    for col,(i,j) in enumerate(zip(*alignment.indices)):
        if (i < 0) != (j < 0):
            missing,other = (a,b) if i < 0 else (b,a)
            gap_q,base_q = (fq,rq) if i < 0 else (rq,fq)
            cursor,base_pos = (fc,int(j)) if i < 0 else (rc,int(i))
            base = other[col]
            if ((col == 0 or missing[col-1] != '-')
                    and (col+1 == len(a) or missing[col+1] != '-') and base in 'ACGT'):
                left=right=col
                while left>0 and missing[left-1]==other[left-1]==base:
                    left-=1
                while right+1<len(a) and missing[right+1]==other[right+1]==base:
                    right+=1
                supports=[]
                for position in range(left,right+1):
                    shift=position-col
                    at=cursor+shift
                    flank=min(gap_q[at-1:at+1]) if 0<at<len(gap_q) else 0
                    supports.append({'column':position+1,'support_q':int(min(base_q[base_pos+shift],flank))})
                evidence.append({'column':col+1,'kind':'F Gap' if i<0 else 'R Gap',
                                 'min_support_q':min(x['support_q'] for x in supports),
                                 'max_support_q':max(x['support_q'] for x in supports),
                                 'placements':supports})
        if i>=0:fc=int(i)+1
        if j>=0:rc=int(j)+1
    return evidence


def _align_overlap(forward: Read, reverse: Read, scores, alignment_limit=1, return_all=False):
    """지정된 점수로 양방향 국소 정렬을 평가한다."""
    if not forward.sequence or not reverse.sequence:
        return None
    match, mismatch, gap_open, gap_extend = scores
    aligner = PairwiseAligner(mode="local", match_score=match, mismatch_score=mismatch,
                              open_gap_score=gap_open, extend_gap_score=gap_extend)
    aligner.wildcard = "N"
    fseq = normalize_sequence(forward.sequence)
    candidates = []
    for complemented in (True, False):
        rseq = normalize_sequence(
            str(Seq(reverse.sequence).reverse_complement()) if complemented else reverse.sequence
        )
        rq = reverse.qualities[::-1] if complemented else reverse.qualities
        try:
            alignments = aligner.align(fseq, rseq)
        except IndexError:
            continue
        for alignment in islice(alignments, alignment_limit):
            matches = mismatches = gaps = ambiguous = q20_matches = q20_conflicts = 0
            q20_gap_conflicts = q20_base_conflicts = 0
            longest_gap = gap_run = 0
            markers, events, q20_agreements = [], [], []
            f_cursor, r_cursor = int(alignment.coordinates[0, 0]), int(alignment.coordinates[1, 0])
            for i, j in zip(*alignment.indices):
                if i < 0 or j < 0:
                    gaps += 1
                    gap_run += 1
                    longest_gap = max(longest_gap, gap_run)
                    # Gap의 품질 충돌은 반대 read의 양쪽 인접 염기도 뒷받침해야 한다.
                    # 한 read의 높은 Q만으로 저품질 상대 구간을 충돌로 세지 않는다.
                    other_q, cursor = (rq, r_cursor) if i >= 0 else (forward.qualities, f_cursor)
                    flank_q = min(other_q[cursor - 1:cursor + 1]) if 0 < cursor < len(other_q) else 0
                    q = min(forward.qualities[i] if i >= 0 else rq[j], flank_q)
                    q20_conflicts += q >= 20
                    q20_gap_conflicts += q >= 20
                    events.append({"column": len(markers) + 1, "kind": "R Gap" if i >= 0 else "F Gap",
                                   "f_position": int(i) + 1 if i >= 0 else None,
                                   "r_position": int(j) + 1 if j >= 0 else None,
                                   "support_q": int(q)})
                    if i >= 0:
                        f_cursor = i + 1
                    if j >= 0:
                        r_cursor = j + 1
                    markers.append(" ")
                    q20_agreements.append(False)
                    continue
                gap_run = 0
                f_cursor, r_cursor = i + 1, j + 1
                q = min(forward.qualities[i], rq[j])
                q20_agreements.append(fseq[i] in "ACGT" and fseq[i] == rseq[j] and q >= 20)
                if fseq[i] not in "ACGT" or rseq[j] not in "ACGT":
                    ambiguous += 1
                    q20_conflicts += q >= 20
                    q20_base_conflicts += q >= 20
                    events.append({"column": len(markers) + 1, "kind": "모호한 염기",
                                   "f_position": int(i) + 1, "r_position": int(j) + 1, "support_q": int(q)})
                    markers.append("?")
                elif fseq[i] == rseq[j]:
                    matches += 1
                    q20_matches += q >= 20
                    markers.append("|")
                else:
                    mismatches += 1
                    q20_conflicts += q >= 20
                    q20_base_conflicts += q >= 20
                    events.append({"column": len(markers) + 1, "kind": "염기 불일치",
                                   "f_position": int(i) + 1, "r_position": int(j) + 1, "support_q": int(q)})
                    markers.append(".")
            paired = matches + mismatches + ambiguous
            coordinates = alignment.coordinates
            fs, fe, rs, re_ = (int(coordinates[0, 0]), int(coordinates[0, -1]),
                                int(coordinates[1, 0]), int(coordinates[1, -1]))
            # 연결되는 두 끝에 남은 Q20 이상 염기를 센다. 전체 read를 포함하는
            # 정렬도 유효한 배치로 고려하여 길이가 다른 완전 겹침을 배제하지 않는다.
            placements = [
                (sum(q >= 20 for q in forward.qualities[fe:]) + sum(q >= 20 for q in rq[:rs]),
                 len(fseq) - fe + rs, "F → R"),
                (sum(q >= 20 for q in rq[re_:]) + sum(q >= 20 for q in forward.qualities[:fs]),
                 len(rseq) - re_ + fs, "R → F"),
                (sum(q >= 20 for q in forward.qualities[:fs] + forward.qualities[fe:]),
                 fs + len(fseq) - fe, "R 안에 F 포함"),
                (sum(q >= 20 for q in rq[:rs] + rq[re_:]),
                 rs + len(rseq) - re_, "F 안에 R 포함"),
            ]
            junction_q20, junction_raw, connection = min(placements, key=lambda p: (p[0], p[1]))
            support = q20_matches + q20_conflicts
            candidates.append({
                "score": float(alignment.score), "paired_bases": paired,
                "gap_identity": 100 * matches / (paired + gaps) if paired + gaps else 0,
                "matches": matches, "mismatches": mismatches, "gaps": gaps,
                "ambiguous": ambiguous, "longest_gap": longest_gap,
                "q20_matches": int(q20_matches), "q20_conflicts": int(q20_conflicts),
                "q20_gap_conflicts": int(q20_gap_conflicts), "q20_base_conflicts": int(q20_base_conflicts),
                "q20_conflict_rate": q20_conflicts / support if support else 0,
                "quality_identity": 100 * q20_matches / support if support else 0,
                "junction_unaligned": int(junction_raw), "junction_q20": int(junction_q20),
                "connection": connection,
                "reverse_orientation": "Reverse complement" if complemented else "원본 방향",
                "forward_start": fs, "forward_end": fe, "reverse_start": rs, "reverse_end": re_,
                "aligned_f": str(alignment[0]), "aligned_r": str(alignment[1]),
                "markers": "".join(markers),
                "events": events,
                "equivalent_gap_support": equivalent_single_gap_support(alignment, fseq, rseq, forward.qualities, rq),
                "conflict_cluster": conflict_cluster(events, len(markers)),
                "q20_gap_regions": supported_gap_regions(events),
                "gap_outer_q20_anchors": gap_outer_q20_anchors(events, q20_agreements),
                "opposing_gap_pair": opposing_gap_pair_evidence(events, q20_agreements),
            })
    if return_all:
        return candidates
    return max(candidates, key=lambda x: (x["score"], x["paired_bases"], -x["junction_q20"])) if candidates else None


def inspect_overlap(forward: Read, reverse: Read):
    """긴 겹침과 말단 확장을 보수적으로 평가한 겹침을 함께 계산한다.

    보수적 비교의 점수는 제공된 두 실제 정렬의 끝 좌표와 대응했다.
    두 비교는 동일한 절단 서열을 사용하며 별도의 조립 프로그램을 실행하지 않는다.
    """
    overlap = _align_overlap(forward, reverse, PRIMARY_OVERLAP_SCORES)
    if overlap is not None:
        overlap["core_alignment"] = _align_overlap(forward, reverse, CONSERVATIVE_OVERLAP_SCORES)
        core = overlap['core_alignment']
        if (core and MIN_OVERLAP_BASES <= overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
                and overlap['gaps'] == 2
                and sum(e['max_support_q'] >= 20 for e in overlap['equivalent_gap_support']) == 2
                and overlap['mismatches'] == overlap['ambiguous'] == 0 and core['gaps'] == 1):
            candidates = _align_overlap(forward, reverse, (1, -2, -4, -3),
                                        alignment_limit=MAX_TIED_CORE_ALIGNMENTS, return_all=True)
            def signature(item):
                return tuple(item[k] for k in ('aligned_f','aligned_r','forward_start','forward_end','reverse_start','reverse_end'))
            seen = {signature(core)}
            tied = []
            for candidate in candidates:
                key = signature(candidate)
                if (candidate['score'] == core['score']
                        and candidate['reverse_orientation'] == core['reverse_orientation']
                        and key not in seen):
                    seen.add(key)
                    tied.append(candidate)
            if tied:
                overlap['tied_core_alignments'] = tied
        # 같은 염기 안의 Gap 이동 때문에 바깥 지지 길이가 달라질 수 있다.
        # 혼합 품질 단염기 Gap 쌍의 좁은 후보에만, 같은 최고 점수의 배치를 비교한다.
        ranges = overlap['equivalent_gap_support']
        if (core and overlap['gaps']==2 and core['gaps']==2
                and overlap['mismatches']==overlap['ambiguous']==0
                and overlap['junction_unaligned']==core['junction_unaligned']==0
                and overlap['q20_matches']>=MIN_CLIPPED_CORE_Q20_MATCHES
                and MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                and len(ranges)==2 and {e['kind'] for e in ranges}=={'F Gap','R Gap'}
                and sum(SHORT_GAP_MIN_SUPPORT_Q<=e['max_support_q']<20 for e in ranges)==1
                and sum(20<=e['min_support_q']<SHORT_GAP_MAX_SUPPORT_Q for e in ranges)==1):
            main_candidates=_align_overlap(forward,reverse,(2,-3,-5,-1),
                                            alignment_limit=MAX_TIED_CORE_ALIGNMENTS,return_all=True)
            core_candidates=_align_overlap(forward,reverse,(1,-2,-4,-3),
                                            alignment_limit=MAX_TIED_CORE_ALIGNMENTS,return_all=True)
            def same_key(item):
                return tuple(item[k] for k in ('reverse_orientation','connection','aligned_f','aligned_r',
                    'forward_start','forward_end','reverse_start','reverse_end'))
            core_by_key={same_key(c):c for c in core_candidates
                         if c['score']==core['score'] and c['reverse_orientation']==core['reverse_orientation']}
            tied=[]
            for candidate in main_candidates:
                if (candidate['score']==overlap['score']
                        and candidate['reverse_orientation']==overlap['reverse_orientation']
                        and same_key(candidate) in core_by_key
                        and (same_key(candidate)!=same_key(overlap) or same_key(candidate)!=same_key(core))):
                    tied.append(dict(main=candidate,core=core_by_key[same_key(candidate)]))
            if tied:
                overlap['tied_flanked_gap_alignments']=tied
        # 네 개의 단염기 Gap이 있는 드문 짧은 정렬만 같은 최고 점수의
        # 보수적 배치를 확인한다. 검사 상한을 넘으면 후보 일부만 사용하지 않는다.
        if (core and overlap['gaps']==4 and overlap['longest_gap']==1
                and not overlap['mismatches'] and not overlap['ambiguous']
                and MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                and core['gaps'] in (2,3)):
            candidates=_align_overlap(forward,reverse,(1,-2,-4,-3),
                alignment_limit=MAX_TIED_CORE_ALIGNMENTS+1,return_all=True)
            best=[c for c in candidates if c['score']==core['score']
                  and c['reverse_orientation']==core['reverse_orientation']]
            if len(best)<=MAX_TIED_CORE_ALIGNMENTS:
                overlap['tied_complex_core_alignments']=best
        terminal_ambiguity = unstable_terminal_gap_pair(forward, reverse, overlap)
        if terminal_ambiguity:
            overlap['unstable_terminal_gap_pair'] = terminal_ambiguity
        weak_extension = weak_two_end_extension(forward, reverse, overlap)
        if weak_extension:
            overlap['weak_two_end_extension'] = weak_extension
        variable_gaps = consistent_variable_short_gaps(forward, reverse, overlap)
        if variable_gaps:
            overlap[variable_gaps['rule']] = variable_gaps
    return overlap


def _terminal_gap_pair_ranges(overlap):
    """양끝 단염기 Gap의 동점 품질 범위를 확인하는 좁은 후보 검사."""
    if (not overlap or not MIN_OVERLAP_BASES <= overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['connection'] not in ('F → R', 'R → F')
            or overlap['junction_unaligned'] != 0
            or overlap['gaps'] != 2 or overlap['longest_gap'] != 1
            or overlap['mismatches'] or overlap['ambiguous']
            or overlap['gap_identity'] < MIN_GAP_IDENTITY
            or overlap['q20_matches'] < MIN_Q20_MATCHES):
        return None
    ranges = sorted(overlap['equivalent_gap_support'], key=lambda g: g['column'])
    if (len(ranges) != 2 or {g['kind'] for g in ranges} != {'F Gap', 'R Gap'}
            or any(g['min_support_q'] >= SHORT_GAP_MIN_SUPPORT_Q for g in ranges)
            or sum(g['max_support_q'] < 20 for g in ranges) != 1):
        return None
    # 어느 동점 위치를 고르더라도 두 Gap이 서로 반대쪽 말단에 있어야 한다.
    columns = len(overlap['markers'])
    if (max(p['column'] for p in ranges[0]['placements']) > LOW_QUALITY_END_COLUMNS
            or columns - min(p['column'] for p in ranges[1]['placements']) + 1 > LOW_QUALITY_END_COLUMNS):
        return None
    return ranges


def _equivalent_gap_source_key(overlap, gap):
    """반복 염기 안의 동점 Gap을 같은 원본 read 위치 집합으로 비교한다."""
    event = next(e for e in overlap['events'] if e['column'] == gap['column'])
    position = event['r_position'] if gap['kind'] == 'F Gap' else event['f_position']
    return (gap['kind'], tuple(position + p['column'] - gap['column'] for p in gap['placements']))


def unstable_terminal_gap_pair(forward, reverse, overlap):
    """낮은 Q 배치만 선택해 양끝의 불안정한 Gap 쌍을 통과시키지 않는다.

    두 Gap 모두 동점 배치 중 Q10 미만이 있고, 하나는 항상 Q20 미만,
    다른 하나는 Q20 경계를 넘나드는 짧은 연결만 검사한다. 모든 최고 점수
    배치에서 양끝 연속 Q20 지지가 부족하고, 보수적 동점 정렬 중 한 개가
    짧은 말단 Gap을 제외해도 다른 Gap의 품질 모호성이 남는 경우에 한한다.
    동점 후보가 검사 상한을 넘거나 내부 배치/방향이 달라지면 적용하지 않는다.
    동일한 원본 서열·Q를 사용한 경험적 보정이며 실제 조립기의 실패 로그는 아니다.
    """
    ranges = _terminal_gap_pair_ranges(overlap)
    core = overlap.get('core_alignment') if overlap else None
    if not ranges or not core:
        return None
    keys = {_equivalent_gap_source_key(overlap, g) for g in ranges}
    variable = next(g for g in ranges if g['max_support_q'] >= 20)
    variable_key = _equivalent_gap_source_key(overlap, variable)
    groups = []
    for scores, reference in (((2, -3, -5, -1), overlap), ((1, -2, -4, -3), core)):
        candidates = _align_overlap(forward, reverse, scores,
            alignment_limit=MAX_TIED_CORE_ALIGNMENTS + 1, return_all=True)
        best = [c for c in candidates if c['score'] == reference['score']]
        if (not best or len(best) > MAX_TIED_CORE_ALIGNMENTS
                or any(c['reverse_orientation'] != overlap['reverse_orientation'] for c in best)):
            return None
        groups.append(best)
    main_candidates, core_candidates = groups
    best_anchors = {'left': 0, 'right': 0}
    span_keys = ('forward_start', 'forward_end', 'reverse_start', 'reverse_end')
    for candidate in main_candidates:
        equivalent = _terminal_gap_pair_ranges(candidate)
        if (not equivalent or any(candidate[k] != overlap[k] for k in span_keys)
                or candidate['connection'] != overlap['connection']
                or {_equivalent_gap_source_key(candidate, g) for g in equivalent} != keys):
            return None
        for side in best_anchors:
            best_anchors[side] = max(best_anchors[side], candidate['gap_outer_q20_anchors'][side])
    if max(best_anchors.values()) >= MIN_GAP_PAIR_OUTER_Q20:
        return None
    clipped = []
    for candidate in core_candidates:
        if (candidate['connection'] != overlap['connection']
                or candidate['mismatches'] or candidate['ambiguous']
                or candidate['q20_matches'] < MIN_Q20_MATCHES
                or candidate['gap_identity'] < MIN_GAP_IDENTITY
                or candidate['longest_gap'] != 1):
            return None
        candidate_keys = {_equivalent_gap_source_key(candidate, g)
                          for g in candidate['equivalent_gap_support']}
        if candidate['gaps'] == 2 and candidate_keys == keys:
            if any(candidate[k] != overlap[k] for k in span_keys):
                return None
            continue
        if candidate['gaps'] != 1 or candidate_keys != {variable_key}:
            return None
        left = [candidate[f'{role}_start'] - overlap[f'{role}_start'] for role in ('forward', 'reverse')]
        right = [overlap[f'{role}_end'] - candidate[f'{role}_end'] for role in ('forward', 'reverse')]
        removed = len(overlap['markers']) - len(candidate['markers'])
        if (min(left + right) < 0 or (any(left) and any(right))
                or not 1 <= removed <= MAX_CORE_TRIM_COLUMNS
                or candidate['junction_unaligned'] > MAX_SHORT_LOW_Q_JUNCTION):
            return None
        clipped.append(dict(excluded_columns=removed, paired_bases=candidate['paired_bases'],
                            q20_matches=candidate['q20_matches'],
                            junction_unaligned=candidate['junction_unaligned']))
    if not clipped:
        return None
    return {'gap_support_ranges': [dict(kind=g['kind'], min_support_q=g['min_support_q'],
                max_support_q=g['max_support_q'], source_positions=list(_equivalent_gap_source_key(overlap,g)[1]))
                for g in ranges],
            'best_outer_q20_anchors': best_anchors,
            'main_tied_alignments_checked': len(main_candidates),
            'core_tied_alignments_checked': len(core_candidates),
            'clipped_core_candidates': clipped,
            'retained_gap_support_range': [variable['min_support_q'], variable['max_support_q']]}


def _short_end_extension_events(overlap):
    """겉으로 연결 끝에 닿은 짧은 정렬에서 양끝의 차이를 찾는다."""
    if (not MIN_OVERLAP_BASES <= overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['connection'] not in ('F → R', 'R → F')
            or overlap['junction_unaligned'] or overlap['gaps'] != 2 or overlap['longest_gap'] != 1
            or overlap['mismatches'] != 1 or overlap['ambiguous']
            or overlap['gap_identity'] < MIN_GAP_IDENTITY or overlap['q20_matches'] < MIN_Q20_MATCHES):
        return None
    size = len(overlap['markers'])
    mismatch = next(e for e in overlap['events'] if e['kind'] == '염기 불일치')
    if mismatch['support_q'] >= SHORT_GAP_MIN_SUPPORT_Q:
        return None
    if mismatch['column'] <= MAX_CORE_TRIM_COLUMNS:
        mismatch_side = 'left'
    elif size - mismatch['column'] + 1 <= MAX_CORE_TRIM_COLUMNS:
        mismatch_side = 'right'
    else:
        return None
    gaps = overlap['equivalent_gap_support']
    if (len(gaps) != 2 or {g['kind'] for g in gaps} != {'F Gap', 'R Gap'}
            or any(g['min_support_q'] >= SHORT_GAP_MIN_SUPPORT_Q for g in gaps)
            or sum(g['max_support_q'] < 20 for g in gaps) != 1):
        return None
    weak, variable = sorted(gaps, key=lambda g: g['max_support_q'])
    # 낮은 Q의 Gap과 염기 차이는 서로 반대편 끝에 있다.
    if any((p['column'] if mismatch_side == 'right' else size - p['column'] + 1)
           > LOW_QUALITY_END_COLUMNS for p in weak['placements']):
        return None
    return weak, variable, mismatch, mismatch_side


def _end_clip_columns(main, core):
    """같은 read 좌표에서 양끝 열만 뺀 연속 구간인지 확인한다."""
    core_size = len(core['markers'])
    removed = len(main['markers']) - core_size
    for left in range(max(0, removed - MAX_CORE_TRIM_COLUMNS), min(removed, MAX_CORE_TRIM_COLUMNS) + 1):
        right = removed - left
        end = left + core_size
        for role, key in (('forward', 'aligned_f'), ('reverse', 'aligned_r')):
            s = main[key]
            if (s[left:end] != core[key]
                    or main[f'{role}_start'] + left - s[:left].count('-') != core[f'{role}_start']
                    or main[f'{role}_end'] - (right - s[end:].count('-')) != core[f'{role}_end']):
                break
        else:
            return {'left': left, 'right': right}
    return None


def weak_two_end_extension(forward, reverse, overlap):
    """짧은 연결을 완성한 말단 열이 품질 지지를 더하는지 확인한다.

    모든 최고 점수 배치에서 바깥 Q20 연속 지지가 짧고, 보수적 정렬로
    바꾸면 약한 염기 차이가 있는 끝이 잘려야 한다. 동점 보수적 정렬 중
    하나 이상은 반대편 약한 Gap도 빠지되, 남은 Gap의 Q20 모호성은
    유지되어야 한다. 다른 원본 좌표나 방향의 후보가 있으면 적용하지 않는다.
    """
    ends = _short_end_extension_events(overlap)
    core = overlap.get('core_alignment')
    if not ends or not core:
        return None
    weak, variable, mismatch, side = ends
    weak_key = _equivalent_gap_source_key(overlap, weak)
    variable_key = _equivalent_gap_source_key(overlap, variable)
    span_keys = ('forward_start', 'forward_end', 'reverse_start', 'reverse_end')
    bounds = ('min_support_q', 'max_support_q')

    groups = []
    for scores, reference in (((2, -3, -5, -1), overlap), ((1, -2, -4, -3), core)):
        candidates = _align_overlap(forward, reverse, scores,
            alignment_limit=MAX_TIED_CORE_ALIGNMENTS + 1, return_all=True)
        if not candidates or max(c['score'] for c in candidates) != reference['score']:
            return None
        best = [c for c in candidates if c['score'] == reference['score']]
        if (len(best) > MAX_TIED_CORE_ALIGNMENTS or any(c['connection'] != overlap['connection']
                or c['reverse_orientation'] != overlap['reverse_orientation'] for c in best)):
            return None
        groups.append(best)
    mains, cores = groups
    anchors = {s: max(c['gap_outer_q20_anchors'][s] for c in mains) for s in ('left', 'right')}
    if max(anchors.values()) >= MIN_GAP_PAIR_OUTER_Q20:
        return None
    for main in mains:
        alternative = _short_end_extension_events(main)
        if (not alternative or any(main[k] != overlap[k] for k in span_keys)
                or alternative[2:] != (mismatch, side)
                or _equivalent_gap_source_key(main, alternative[0]) != weak_key
                or _equivalent_gap_source_key(main, alternative[1]) != variable_key):
            return None

    one_gap_cores = []
    for candidate in cores:
        if (candidate['gaps'] not in (1, 2) or candidate['longest_gap'] != 1
                or candidate['mismatches'] or candidate['ambiguous']
                or candidate['paired_bases'] < MIN_OVERLAP_BASES
                or candidate['q20_matches'] < MIN_Q20_MATCHES or candidate['gap_identity'] < MIN_GAP_IDENTITY):
            return None
        keys = {_equivalent_gap_source_key(candidate, g): g for g in candidate['equivalent_gap_support']}
        expected_keys = {variable_key} if candidate['gaps'] == 1 else {weak_key, variable_key}
        if set(keys) != expected_keys:
            return None
        gap = keys[variable_key]
        if any(gap[k] != variable[k] for k in bounds):
            return None
        size = len(candidate['markers'])
        if (any((p['column'] if side == 'left' else size - p['column'] + 1) > LOW_QUALITY_END_COLUMNS
                for p in gap['placements']) or candidate['gap_outer_q20_anchors'][side] >= MIN_GAP_PAIR_OUTER_Q20):
            return None
        for main in mains:
            clip = _end_clip_columns(main, candidate)
            extra_q20 = main['q20_matches'] - candidate['q20_matches']
            if (not clip or not clip[side] or not 0 <= extra_q20 <= MAX_END_EXTENSION_Q20_MATCHES
                    or not candidate['junction_unaligned']):
                continue
            if candidate['gaps'] == 1:
                if not all(clip.values()):
                    continue
                one_gap_cores.append(dict(excluded_columns=clip, additional_q20_matches=extra_q20,
                    paired_bases=candidate['paired_bases'], q20_matches=candidate['q20_matches'],
                    junction_unaligned=candidate['junction_unaligned'], junction_q20=candidate['junction_q20']))
            break
        else:
            return None
    if not one_gap_cores:
        return None
    return dict(main_tied_alignments_checked=len(mains), core_tied_alignments_checked=len(cores),
        best_outer_q20_anchors=anchors, mismatch=mismatch, weak_gap_support_range=[weak[k] for k in bounds],
        retained_gap_support_range=[variable[k] for k in bounds], one_gap_cores=one_gap_cores)


def _variable_short_gap_pattern(overlap):
    """두 점수의 동점 배치 전체를 비교할 중간 품질 단염기 Gap 후보."""
    if (not overlap or not MIN_OVERLAP_BASES <= overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['connection'] not in ('F → R', 'R → F')
            or overlap['gaps'] not in (2, 3) or overlap['longest_gap'] != 1
            or overlap['mismatches'] or overlap['ambiguous'] or overlap['q20_base_conflicts']
            or overlap['gap_identity'] < MIN_GAP_IDENTITY
            or overlap['q20_matches'] < MIN_CLIPPED_CORE_Q20_MATCHES
            or overlap['junction_q20'] > MAX_SHORT_LOW_Q_JUNCTION
            or overlap['junction_unaligned'] > MAX_SHORT_LOW_Q_JUNCTION):
        return None
    gaps = overlap['equivalent_gap_support']
    if len(gaps) != overlap['gaps'] or {g['kind'] for g in gaps} != {'F Gap', 'R Gap'}:
        return None
    strong = [g for g in gaps if 20 <= g['min_support_q'] < SHORT_GAP_MAX_SUPPORT_Q]
    variable = [g for g in gaps if SHORT_GAP_MIN_SUPPORT_Q <= g['min_support_q'] < 20
                and g['max_support_q'] < SHORT_GAP_MAX_SUPPORT_Q]
    if len(strong) != 1 or len(variable) != len(gaps) - 1:
        return None
    if any(g['kind'] == strong[0]['kind'] for g in variable):
        return None
    extra = {}
    if len(gaps) == 2:
        if variable[0]['max_support_q'] < 20:
            # Q20 미만으로 유지되는 Gap은 모든 후보를 수집한 뒤 실제 동점 배치의
            # 양쪽 바깥 지지를 확인한다. 한쪽 최대값씩 따로 조합하지 않는다.
            extra['stable_low_gap'] = True
        elif min(overlap['gap_outer_q20_anchors'].values()) < MIN_VARIABLE_GAP_OUTER_Q20:
            return None
        rule = 'supported_variable_gap_pair'
    else:
        if not any(g['max_support_q'] >= 20 for g in variable):
            return None
        first, last = sorted(variable, key=lambda g:g['column'])
        spacing = (max(p['column'] for p in last['placements'])
                   - min(p['column'] for p in first['placements']))
        outer = min(max(p['column'] for p in first['placements']) - 1,
                    len(overlap['markers']) - min(p['column'] for p in last['placements']))
        clustered = (all(g['max_support_q'] >= 20 for g in variable)
                     and spacing <= LOW_QUALITY_END_COLUMNS and outer <= LOW_QUALITY_END_COLUMNS
                     and overlap['junction_q20'] == 0)
        if not clustered:
            # 두 약한 Gap이 떨어져 있어도 전체 세 차이가 짧은 정렬의 양끝에
            # 걸쳐 남으면 검사한다. 기본·보수적 모든 후보의 동일 좌표가 필수다.
            left_gap, right_gap = min(gaps,key=lambda g:g['column']), max(gaps,key=lambda g:g['column'])
            if (max(p['column'] for p in left_gap['placements']) - 1 > LOW_QUALITY_END_COLUMNS
                    or len(overlap['markers']) - min(p['column'] for p in right_gap['placements']) > LOW_QUALITY_END_COLUMNS):
                return None
            extra['distributed_terminal_chain'] = True
        rule = 'persistent_variable_gap_cluster'
    return dict(rule=rule, gap_count=len(gaps), source_gaps={_equivalent_gap_source_key(overlap,g):
                (g['min_support_q'],g['max_support_q']) for g in gaps}, **extra)


def _equivalent_flank_support(candidates):
    """한 개의 실제 동점 배치에서 양쪽 Q20 바깥 지지가 함께 충족되는지 확인."""
    valid = [c for c in candidates if min(c['gap_outer_q20_anchors'].values()) >= MIN_FLANKED_GAP_Q20_ANCHOR]
    if not valid:
        return None
    chosen = max(valid,key=lambda c:min(c['gap_outer_q20_anchors'].values()))
    return {'supported_outer_q20_anchors':chosen['gap_outer_q20_anchors'],
            'supported_gap_events':chosen['events'], 'stable_low_gap':True}


def consistent_variable_short_gaps(forward, reverse, overlap):
    """선택된 낮은 Gap Q 한 개로 전체 길이 차이를 축소해 해석하지 않는다.

    기본·보수적 정렬의 모든 최고 점수 후보가 같은 read 구간과 동일한
    Gap 원본 위치 집합을 유지해야 한다. 중간 품질 Gap 두 곳과, 같은
    방향의 차이가 추가되어 유지되는 세 곳을 구분한다. 짧은 말단만
    제외하는 경우에도 모든 후보가 같은 중심으로 대응하는지 검사한다.
    검사 상한을 넘거나 방향·중심 좌표가 달라지면 적용하지 않는다.
    """
    core = overlap.get('core_alignment')
    if core and _variable_short_gap_pattern(core):
        clipped = _consistent_clipped_variable_pair(forward,reverse,overlap)
        if clipped:
            return clipped
    pattern = _variable_short_gap_pattern(overlap)
    if not pattern or not core:
        return None
    span_keys = ('connection','reverse_orientation','forward_start','forward_end','reverse_start','reverse_end')
    if any(overlap[k] != core[k] for k in span_keys):
        return None
    groups = []
    for scores, reference in (((2,-3,-5,-1),overlap),((1,-2,-4,-3),core)):
        candidates = _align_overlap(forward,reverse,scores,
            alignment_limit=MAX_TIED_CORE_ALIGNMENTS+1,return_all=True)
        if not candidates or max(c['score'] for c in candidates) != reference['score']:
            return None
        best = [c for c in candidates if c['score'] == reference['score']]
        if not best or len(best) > MAX_TIED_CORE_ALIGNMENTS:
            return None
        for candidate in best:
            if (any(candidate[k] != overlap[k] for k in span_keys)
                    or _variable_short_gap_pattern(candidate) != pattern):
                return None
        groups.append(best)
    all_candidates = groups[0] + groups[1]
    extra = {}
    if pattern.get('stable_low_gap'):
        common = [a for a in groups[0] if any(_same_alignment_span(a,b) for b in groups[1])]
        extra = _equivalent_flank_support(common)
        if not extra:
            return None
    if pattern.get('distributed_terminal_chain'):
        extra['distributed_terminal_chain'] = True
    best_anchors = {s:max(c['gap_outer_q20_anchors'][s] for c in all_candidates) for s in ('left','right')}
    worst_anchors = {s:min(c['gap_outer_q20_anchors'][s] for c in all_candidates) for s in ('left','right')}
    if pattern['gap_count'] == 3 and max(best_anchors.values()) >= MIN_GAP_PAIR_OUTER_Q20:
        return None
    return dict(rule=pattern['rule'], gap_count=pattern['gap_count'],
        gap_support_ranges=[dict(kind=kind,source_positions=list(positions),min_support_q=bounds[0],max_support_q=bounds[1])
            for (kind,positions),bounds in sorted(pattern['source_gaps'].items())],
        main_tied_alignments_checked=len(groups[0]),core_tied_alignments_checked=len(groups[1]),
        min_outer_q20_anchors=worst_anchors,max_outer_q20_anchors=best_anchors,
        q20_conflict_count_range=[min(c['q20_conflicts'] for c in all_candidates),max(c['q20_conflicts'] for c in all_candidates)],
        paired_bases=overlap['paired_bases'],q20_matches=overlap['q20_matches'],
        junction_unaligned=overlap['junction_unaligned'],junction_q20=overlap['junction_q20'],**extra)


def _consistent_clipped_variable_pair(forward,reverse,overlap):
    """동점 말단의 염기 차이/추가 Gap이 같은 중간 품질 중심으로 대응하는지 확인."""
    core = overlap['core_alignment']
    pattern = _variable_short_gap_pattern(core)
    if not pattern or pattern['gap_count'] != 2:
        return None
    if all(overlap[k] == core[k] for k in ('forward_start','forward_end','reverse_start','reverse_end')):
        return None
    # 안정적인 동일 중심 없이 일부 기본 정렬만 골라 통과시키지 않는다.
    groups=[]
    for scores,ref in (((2,-3,-5,-1),overlap),((1,-2,-4,-3),core)):
        candidates=_align_overlap(forward,reverse,scores,
            alignment_limit=MAX_TIED_CORE_ALIGNMENTS+1,return_all=True)
        if not candidates or max(c['score'] for c in candidates)!=ref['score']:
            return None
        best=[c for c in candidates if c['score']==ref['score']]
        if not best or len(best)>MAX_TIED_CORE_ALIGNMENTS:
            return None
        groups.append(best)
    mains,cores=groups
    span_keys=('connection','reverse_orientation','forward_start','forward_end','reverse_start','reverse_end')
    for c in cores:
        if (_variable_short_gap_pattern(c)!=pattern or any(c[k]!=core[k] for k in span_keys)):
            return None
    flank_evidence = {}
    if pattern.get('stable_low_gap'):
        flank_evidence = _equivalent_flank_support(cores)
        if not flank_evidence:
            return None
    core_keys=set(pattern['source_gaps'])
    matched_cores=set();removed_columns=[]
    for main in mains:
        if (main['connection']!=core['connection'] or main['reverse_orientation']!=core['reverse_orientation']
                or not MIN_OVERLAP_BASES<=main['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                or main['gap_identity']<MIN_GAP_IDENTITY or main['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
                or main['longest_gap']!=1 or main['ambiguous']
                or main['junction_unaligned']>MAX_SHORT_LOW_Q_JUNCTION
                or main['junction_q20']>MAX_SHORT_LOW_Q_JUNCTION):
            return None
        left=[core[f'{r}_start']-main[f'{r}_start'] for r in ('forward','reverse')]
        right=[main[f'{r}_end']-core[f'{r}_end'] for r in ('forward','reverse')]
        removed=len(main['markers'])-len(core['markers'])
        if (min(left+right)<0 or max(left+right)>MAX_CORE_TRIM_COLUMNS
                or (any(left) and any(right)) or not 1<=removed<=MAX_CORE_TRIM_COLUMNS
                or not 0<=main['q20_matches']-core['q20_matches']<=MAX_CORE_TRIM_COLUMNS):
            return None
        gaps={_equivalent_gap_source_key(main,g):g for g in main['equivalent_gap_support']}
        if (not core_keys<=gaps.keys()
                or any((gaps[k]['min_support_q'],gaps[k]['max_support_q'])!=v
                       for k,v in pattern['source_gaps'].items())):
            return None
        extra=set(gaps)-core_keys
        if main['mismatches']==1 and main['gaps']==2 and not extra:
            mismatch=next(e for e in main['events'] if e['kind']=='염기 불일치')
            if mismatch['support_q']>=CORE_CONFLICT_QUALITY_LIMIT:
                return None
            def compatible(c):
                return _end_clip_columns(main,c) is not None
        elif not main['mismatches'] and main['gaps']==3 and len(extra)==1:
            gap=gaps[next(iter(extra))]
            if not SHORT_GAP_MIN_SUPPORT_Q<=gap['min_support_q']<=gap['max_support_q']<CORE_CONFLICT_QUALITY_LIMIT:
                return None
            event=next(e for e in main['events'] if e['column']==gap['column'])
            def compatible(c):
                return bool(_equivalent_clip_matches_v24(main,c,[event],(0,removed)))
        else:
            return None
        found=[i for i,c in enumerate(cores) if compatible(c)]
        if not found:
            return None
        matched_cores.update(found);removed_columns.append(removed)
    if len(matched_cores)!=len(cores):
        return None
    anchors={s:min(c['gap_outer_q20_anchors'][s] for c in cores) for s in ('left','right')}
    return dict(rule='supported_variable_gap_pair',gap_count=2,clipped_primary=True,
        excluded_columns_range=[min(removed_columns),max(removed_columns)],
        main_tied_alignments_checked=len(mains),core_tied_alignments_checked=len(cores),
        gap_support_ranges=[dict(kind=kind,source_positions=list(positions),min_support_q=b[0],max_support_q=b[1])
            for (kind,positions),b in sorted(pattern['source_gaps'].items())],
        min_outer_q20_anchors=anchors, q20_conflict_count_range=[min(c['q20_conflicts'] for c in cores),max(c['q20_conflicts'] for c in cores)],
        paired_bases=core['paired_bases'],q20_matches=core['q20_matches'],
        junction_unaligned=core['junction_unaligned'],junction_q20=core['junction_q20'],**flank_evidence)


def terminal_gap_pair(overlap):
    """연결 끝까지 정렬된 단염기 gap 쌍에 대한 경험적 예외.

    추가 gap·불일치·모호한 염기·정렬 밖 연결 말단이 있으면 적용하지 않는다.
    서로 반대 방향의 gap은 바깥쪽 연속 Q20 일치가 한쪽 이상 충분해야 한다.
    같은 방향의 두 gap은 한 gap이 정렬 끝의 제한된 범위에 있을 때만 허용한다.
    관측 사례에서 얻은 보정이며 실제 조립 알고리즘을 복원한 규칙은 아니다.
    """
    eligible = (overlap["connection"] in ("F → R", "R → F")
            and overlap["junction_unaligned"] == 0
            and overlap["gaps"] == overlap["q20_gap_conflicts"] == 2
            and overlap["longest_gap"] == 1
            and overlap["mismatches"] == overlap["ambiguous"] == 0
            and overlap["q20_base_conflicts"] == 0)
    if not eligible:
        return False
    counts = overlap["q20_gap_regions"]
    if counts == {"F": 1, "R": 1}:
        return max(overlap["gap_outer_q20_anchors"].values()) >= MIN_GAP_PAIR_OUTER_Q20
    if sorted(counts.values()) != [0, 2]:
        return False
    columns = len(overlap["markers"])
    return any(min(e["column"], columns - e["column"] + 1) <= TERMINAL_GAP_COLUMNS
               for e in overlap["events"])


def terminal_low_quality_gap_regions(overlap):
    """미정렬 연결 끝과 함께 남는 복수 저품질 말단 gap 구간.

    같은 방향의 연속 gap은 길이와 관계없이 한 구간으로 센다. 구간 전체가
    Q20 미만이고 같은 말단 검사창 안에 들어가야 한다. 높은 품질의 일부를
    창 밖으로 잘라 저품질 gap으로 바꾸거나, 한 긴 gap을 여러 개로 세지 않는다.
    제공된 실제 출력으로 보완한 경험적 검사이며 조립 알고리즘의 복원은 아니다.
    """
    if overlap is None or overlap["junction_unaligned"] == 0:
        return []
    regions = []
    for event in overlap["events"]:
        if event["kind"] not in ("F Gap", "R Gap"):
            continue
        if (regions and regions[-1]["kind"] == event["kind"]
                and regions[-1]["end_column"] + 1 == event["column"]):
            region = regions[-1]
            region["end_column"] = event["column"]
            region["max_support_q"] = max(region["max_support_q"], event["support_q"])
        else:
            regions.append({"kind": event["kind"], "start_column": event["column"],
                            "end_column": event["column"], "max_support_q": event["support_q"]})
    columns = len(overlap["markers"])
    for start, end in ((1, min(columns, LOW_QUALITY_END_COLUMNS)),
                       (max(1, columns - LOW_QUALITY_END_COLUMNS + 1), columns)):
        low = [region for region in regions
               if start <= region["start_column"] <= region["end_column"] <= end
               and region["max_support_q"] < 20]
        if len(low) >= 2:
            return low
    return []


def unresolved_low_quality_end(overlap):
    """말단의 복합 저품질 차이와 미정렬 연결 경계가 함께 남는지 확인."""
    if overlap["junction_unaligned"] == 0:
        return False
    if terminal_low_quality_gap_regions(overlap):
        return True
    columns = len(overlap["markers"])
    for start, end in ((1, min(columns, LOW_QUALITY_END_COLUMNS)),
                       (max(1, columns - LOW_QUALITY_END_COLUMNS + 1), columns)):
        events = [e for e in overlap["events"]
                  if start <= e["column"] <= end and e["support_q"] < 20]
        if (any(e["kind"] in ("F Gap", "R Gap") for e in events)
                and any(e["kind"] in ("염기 불일치", "모호한 염기") for e in events)):
            return True
    return False


def unsupported_terminal_extension(overlap):
    """짧은 겹침에서 품질 지지 없이 Gap만 늘리는 말단 확장을 찾는다.

    보수적 정렬의 서열·좌표가 원래 정렬 안에 있고 내부 차이가 유지될 때만 비교한다.
    제외되는 말단 차이는 모두 Q20 미만이어야 하며, 확장으로 양쪽 Q20
    일치가 하나도 늘지 않고 연결 경계도 미정렬 상태일 때만 표시한다.
    기존의 짧은 겹침·말단 검사 범위를 재사용한 경험적 검사다.
    실제 조립기의 말단 처리 규칙을 재현하거나 염기를 다시 절단하지 않는다.
    """
    if not overlap:
        return None
    core = overlap.get("core_alignment")
    if (not core or overlap["paired_bases"] > MAX_SHORT_GAP_PAIR_BASES
            or overlap["connection"] not in ("F → R", "R → F")
            or overlap["junction_unaligned"] == 0
            or core["connection"] != overlap["connection"]
            or core["reverse_orientation"] != overlap["reverse_orientation"]
            or core["paired_bases"] < MIN_OVERLAP_BASES
            or core["q20_matches"] < MIN_Q20_MATCHES
            or core["q20_matches"] != overlap["q20_matches"]):
        return None
    removed = len(overlap["markers"]) - len(core["markers"])
    if not 1 <= removed <= LOW_QUALITY_END_COLUMNS:
        return None
    for role, key in (("forward", "aligned_f"), ("reverse", "aligned_r")):
        start, end = core[f"{role}_start"], core[f"{role}_end"]
        if not overlap[f"{role}_start"] <= start <= end <= overlap[f"{role}_end"]:
            return None
        offset = start - overlap[f"{role}_start"]
        if (overlap[key].replace("-", "")[offset:offset + end - start]
                != core[key].replace("-", "")):
            return None
    # 정렬 열은 말단 제외에 따라 이동하므로 실제 read 좌표와 Q로 대조한다.
    # 남은 Gap/불일치의 위치나 Q가 바뀌면 내부 재정렬로 보고 적용하지 않는다.
    def signature(event):
        return tuple(event[key] for key in ("kind", "f_position", "r_position", "support_q"))

    original_events = [signature(e) for e in overlap["events"]]
    core_events = [signature(e) for e in core["events"]]
    if any(event not in original_events for event in core_events):
        return None
    excluded = [e for e in overlap["events"] if signature(e) not in core_events]
    gaps = [e for e in excluded if e["kind"] in ("F Gap", "R Gap")]
    if not gaps or any(e["support_q"] >= 20 for e in excluded):
        return None
    left = max(core[f"{role}_start"] - overlap[f"{role}_start"]
               for role in ("forward", "reverse"))
    right = max(overlap[f"{role}_end"] - core[f"{role}_end"]
                for role in ("forward", "reverse"))
    # 말단 반복 염기에서 Gap이 경계의 같은 염기로 한 칸 이동하는 경우를 포함한다.
    # 그보다 내부의 차이가 사라지는 비교는 허용하지 않는다.
    if not all((left > 0 and e["column"] <= left + 1)
               or (right > 0 and e["column"] >= len(overlap["markers"]) - right)
               for e in excluded):
        return None
    return {"extension_columns": removed,
            "extension_paired_bases": overlap["paired_bases"] - core["paired_bases"],
            "additional_q20_matches": 0,
            "excluded_gap_columns": [e["column"] for e in gaps],
            "excluded_gap_max_q": max(e["support_q"] for e in gaps),
            "core_paired_bases": core["paired_bases"],
            "core_gaps": core["gaps"]}


def terminal_realign_supported(overlap):
    """실제 염기를 바꾸지 않고 짧은 말단만 제외한 대체 정렬의 제한적 인정.

    내부 gap 배치나 방향이 달라진 정렬, 고품질 충돌을 숨기는 절단은 제외한다.
    이 허용 범위는 검증 자료로 보정한 값이며 보편적인 조립 기준이 아니다.
    """
    core = overlap.get("core_alignment")
    if not core or overlap["q20_base_conflicts"] == 0:
        return False
    if (core["connection"] != overlap["connection"]
            or core["reverse_orientation"] != overlap["reverse_orientation"]
            or core["connection"] not in ("F → R", "R → F")
            or core["mismatches"] or core["ambiguous"]
            or core["paired_bases"] < MIN_OVERLAP_BASES
            or core["q20_matches"] < MIN_Q20_MATCHES
            or core["gap_identity"] < MIN_GAP_IDENTITY
            or core["junction_q20"] > MAX_Q20_JUNCTION
            or core["longest_gap"] > MAX_GAP_RUN):
        return False
    if any(e["support_q"] >= CORE_CONFLICT_QUALITY_LIMIT for e in core["events"]):
        return False
    removed = len(overlap["markers"]) - len(core["markers"])
    if not 1 <= removed <= MAX_CORE_TRIM_COLUMNS:
        return False
    # 두 정렬 문자열에서 같은 연속 구간만 허용한다. 내부 재배치는 제외한다.
    for left in range(removed + 1):
        right = left + len(core["markers"])
        if (overlap["aligned_f"][left:right] == core["aligned_f"]
                and overlap["aligned_r"][left:right] == core["aligned_r"]):
            excluded = [e for e in overlap["events"] if not left < e["column"] <= right]
            if (any(e["kind"] in ("염기 불일치", "모호한 염기") and e["support_q"] >= 20
                    for e in excluded)
                    and all(e["support_q"] < CORE_CONFLICT_QUALITY_LIMIT for e in excluded)):
                return True
    return False


def long_overlap_evidence(overlap):
    """긴 저품질 겹침을 위한 제한적 보정의 근거와 각 검사 결과.

    Q20 이상 충돌을 모두 같은 강도로 취급하는 기존 규칙은 낮은 품질이
    많은 긴 겹침을 과도하게 배제할 수 있다. 정렬 열의 과반수가 양쪽 Q20
    지지를 갖지 못하는 긴 연결만 별도 검토한다. Q30 충돌이 반복되거나
    연결 위치·정렬 점수·최소 일치 지지가 부족하면 허용하지 않는다.

    한쪽 read의 Q만으로 충돌을 세지 않는다. Gap도 기존의 양쪽 인접 품질
    규칙을 그대로 사용한다. 파일명, primer, QT 값, 실측 정답은 입력하지
    않는다. 보정 자료 재현을 위한 경험적 기준이며 독립 검증된 확률이 아니다.
    """
    if overlap is None:
        return {"accepted": False, "q20_supported_fraction": None,
                "q30_conflicts": 0, "checks": {}}
    q20_fraction = ((overlap["q20_matches"] + overlap["q20_conflicts"])
                    / max(1, len(overlap["markers"])))
    q30_conflicts = sum(e["support_q"] >= 30 for e in overlap["events"])
    q30_gap_run = longest_supported_gap_run(overlap['events'], 30)
    checks = {
        "겹침 길이": overlap["paired_bases"] > MAX_SHORT_GAP_PAIR_BASES,
        "저품질 비중": q20_fraction < LONG_OVERLAP_MAX_Q20_FRACTION,
        "전체 일치율": overlap["gap_identity"] >= LONG_OVERLAP_MIN_IDENTITY,
        "정렬 점수": overlap["score"] >= LONG_OVERLAP_MIN_SCORE,
        "Q20 일치 지지": overlap["q20_matches"] >= LONG_OVERLAP_MIN_Q20_MATCHES,
        "Q30 충돌": q30_conflicts <= LONG_OVERLAP_MAX_Q30_CONFLICTS,
        "연속 Q30 Gap": q30_gap_run <= 1,
        "연결 배치": overlap["connection"] in ("F → R", "R → F"),
        "연결 경계 잔여": overlap["junction_unaligned"] <= LONG_OVERLAP_MAX_JUNCTION,
        "연결 경계 Q20 잔여": overlap["junction_q20"] <= LONG_OVERLAP_MAX_Q20_JUNCTION,
        "최장 Gap": overlap["longest_gap"] <= MAX_GAP_RUN,
    }
    return {"accepted": all(checks.values()), "q20_supported_fraction": q20_fraction,
            "q30_conflicts": int(q30_conflicts), "q30_gap_run": q30_gap_run, "checks": checks}


def supported_short_gap_pair(overlap):
    """중간의 연속 품질 지지가 있는 중간 품질 단염기 Gap 쌍의 제한적 허용.

    두 정렬에서 같은 read 좌표의 반대 방향 Gap 두 개가 유지되고, 그 사이
    양쪽 Q20 연속 일치가 30 bp 이상일 때만 인정한다. Q10 미만의 불안정한
    Gap, Q30 이상 충돌, 염기 불일치, 고품질 미정렬 끝은 허용하지 않는다.
    실제 ACE 6개로 보정한 경험적 범위이며 독립 검증된 조립 규칙이 아니다.
    샘플명·프라이머·조건·정답 파일은 판정에 사용하지 않는다.
    """
    if not overlap:
        return None
    core = overlap.get("core_alignment")
    if (not core or core.get("connection") != overlap.get("connection")
            or core.get("reverse_orientation") != overlap.get("reverse_orientation")):
        return None
    gaps_by_alignment = []
    for item in (overlap, core):
        pair = item.get("opposing_gap_pair")
        if (not pair or item.get("connection") not in ("F → R", "R → F")
                or not MIN_OVERLAP_BASES <= item.get("paired_bases", 0) <= MAX_SHORT_GAP_PAIR_BASES
                or item.get("gap_identity", 0) < MIN_GAP_IDENTITY
                or item.get("q20_matches", 0) < MIN_Q20_MATCHES
                or item.get("gaps") != 2 or item.get("longest_gap") != 1
                or item.get("mismatches") != 0 or item.get("ambiguous") != 0
                or item.get("q20_base_conflicts") != 0
                or item.get("junction_q20") != 0
                or item.get("junction_unaligned", MAX_SHORT_LOW_Q_JUNCTION + 1) > MAX_SHORT_LOW_Q_JUNCTION
                or pair.get("between_q20_run", 0) < MIN_MIXED_GAP_Q20_RUN):
            return None
        gaps = item.get("events", [])
        if (len(gaps) != 2 or {e["kind"] for e in gaps} != {"F Gap", "R Gap"}
                or not all(SHORT_GAP_MIN_SUPPORT_Q <= e["support_q"] < SHORT_GAP_MAX_SUPPORT_Q
                           for e in gaps)):
            return None
        gaps_by_alignment.append(gaps)
    def signatures(events):
        return sorted(tuple(e[key] for key in ("kind", "f_position", "r_position", "support_q"))
                      for e in events)
    if signatures(gaps_by_alignment[0]) != signatures(gaps_by_alignment[1]):
        return None
    values = [e["support_q"] for e in gaps_by_alignment[0]]
    return {"between_q20_run": overlap["opposing_gap_pair"]["between_q20_run"],
            "core_between_q20_run": core["opposing_gap_pair"]["between_q20_run"],
            "min_gap_support_q": min(values), "max_gap_support_q": max(values),
            "junction_unaligned": overlap["junction_unaligned"],
            "core_junction_unaligned": core["junction_unaligned"]}


def supported_terminal_core(overlap):
    """말단 확장만 불안정하고 중심 정렬은 단순·고품질인 경우의 제한적 허용.

    기존 말단 확장 검사가 확인한 동일 좌표 중심부만 사용한다. 중심에
    Q20 충돌이나 복수 Gap, 염기 불일치가 있으면 허용하지 않는다.
    실제 성공 ACE 2개로 보정했으며 입력 서열이나 정렬을 고쳐 쓰지 않는다.
    """
    extension = unsupported_terminal_extension(overlap)
    if not extension:
        return None
    core = overlap["core_alignment"]
    for item in (overlap, core):
        if (item["gap_identity"] < MIN_GAP_IDENTITY
                or item["mismatches"] or item["ambiguous"] or item["q20_conflicts"]
                or item["junction_q20"] or item["junction_unaligned"] > MAX_SHORT_LOW_Q_JUNCTION
                or item["longest_gap"] > 1):
            return None
    if core["gaps"] > 1 or overlap["gaps"] > 2:
        return None
    return {"extension_columns": extension["extension_columns"],
            "core_paired_bases": core["paired_bases"], "core_q20_matches": core["q20_matches"],
            "core_gaps": core["gaps"], "core_q20_conflicts": core["q20_conflicts"],
            "core_junction_unaligned": core["junction_unaligned"]}


def persistent_same_direction_gaps(overlap):
    """짧은 연결 말단에 반복되는 같은 방향의 길이 차이와 약한 바깥 지지.

    두 정렬에 같은 좌표로 유지되는, 가까운 단염기 Gap 두 개를 확인한다.
    한 개는 Q20 이상이고 다른 하나는 Q20 미만이어야 한다. 동일 방향의
    반복 차이를 기존 '고품질 Gap 한 개' 예외가 무조건 허용하지 않도록 한다.
    """
    if not overlap or overlap['paired_bases']>MAX_SHORT_GAP_PAIR_BASES:
        return None
    core=overlap.get('core_alignment')
    if (not core or core['connection']!=overlap['connection']
            or core['reverse_orientation']!=overlap['reverse_orientation']
            or core['connection'] not in ('F → R','R → F')):
        return None
    gaps=[e for e in core['events'] if e['kind'] in ('F Gap','R Gap')]
    alternatives={e['column']:e for e in core.get('equivalent_gap_support',[])}
    lower_q=[alternatives.get(e['column'],{}).get('min_support_q',e['support_q']) for e in gaps]
    if (len(gaps)!=2 or gaps[0]['kind']!=gaps[1]['kind'] or core['longest_gap']!=1
            or not min(lower_q)<20<=max(lower_q)
            or gaps[1]['column']-gaps[0]['column']>LOW_QUALITY_END_COLUMNS):
        return None
    def signature(e):
        return tuple(e[k] for k in ('kind','f_position','r_position','support_q'))
    if not all(signature(e) in [signature(x) for x in overlap['events']] for e in gaps):
        return None
    left=gaps[0]['column']-1
    right=len(core['markers'])-gaps[1]['column']
    side='left' if left<right else 'right'
    if min(left,right)>LOW_QUALITY_END_COLUMNS or core['gap_outer_q20_anchors'][side]>=MIN_GAP_PAIR_OUTER_Q20:
        return None
    return {'gap_direction':gaps[0]['kind'], 'outer_columns':min(left,right),
            'outer_q20_run':core['gap_outer_q20_anchors'][side],
            'gap_spacing_columns':gaps[1]['column']-gaps[0]['column'],
            'gap_support_q':[e['support_q'] for e in gaps], 'equivalent_min_support_q':lower_q}


def supported_equivalent_gap_core(overlap):
    """짧은 말단 불일치와 동점 Gap 배치가 겹친 경우만 제한적으로 허용.

    연결 끝이 모두 맞는 짧은 정렬에서 Q20~29 불일치 하나만 말단 5열
    이내 제외로 없어져야 한다. 내부에는 반대 방향 단염기 Gap 두 개만
    남고, 같은 염기 안의 동점 배치로 강한 Gap 충돌은 한 개 이하가 되어야
    한다. Q30 염기 불일치, 복수 잔여 충돌, 긴 미정렬 끝은 허용하지 않는다.
    실제 ACE의 말단 제외·Gap 배치를 참고한 경험적 기준이다.
    """
    if not overlap or not MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES:
        return None
    core=overlap.get('core_alignment')
    if (not core or core['connection']!=overlap['connection']
            or core['reverse_orientation']!=overlap['reverse_orientation']
            or overlap['connection'] not in ('F → R','R → F')
            or overlap['junction_unaligned']!=0):
        return None
    if (overlap['gaps']!=2 or core['gaps']!=2
            or overlap['longest_gap']!=1 or core['longest_gap']!=1
            or overlap['mismatches']!=1 or overlap['ambiguous']
            or core['mismatches'] or core['ambiguous'] or not core.get('opposing_gap_pair')
            or core['paired_bases']<MIN_OVERLAP_BASES
            or min(overlap['q20_matches'],core['q20_matches'])<MIN_CLIPPED_CORE_Q20_MATCHES
            or min(overlap['gap_identity'],core['gap_identity'])<MIN_GAP_IDENTITY):
        return None
    removed=len(overlap['markers'])-len(core['markers'])
    if (not 1<=removed<=MAX_CORE_TRIM_COLUMNS
            or core['junction_unaligned']>MAX_CORE_TRIM_COLUMNS
            or core['junction_q20']>MAX_CORE_TRIM_COLUMNS):
        return None
    def signature(e):
        return tuple(e[k] for k in ('kind','f_position','r_position','support_q'))
    original=[e for e in overlap['events'] if e['kind'] in ('F Gap','R Gap')]
    if [signature(e) for e in original]!=[signature(e) for e in core['events']]:
        return None
    mismatch=next(e for e in overlap['events'] if e['kind']=='염기 불일치')
    if not 20<=mismatch['support_q']<CORE_CONFLICT_QUALITY_LIMIT:
        return None
    size=len(core['markers'])
    if not any(overlap['aligned_f'][left:left+size]==core['aligned_f']
               and overlap['aligned_r'][left:left+size]==core['aligned_r']
               and not left<mismatch['column']<=left+size
               for left in range(removed+1)):
        return None
    alternatives=core.get('equivalent_gap_support',[])
    if (len(alternatives)!=2
            or {e['column'] for e in alternatives}!={e['column'] for e in core['events']}
            or sum(e['min_support_q']>=20 for e in alternatives)>1
            or not any(e['min_support_q']<20<=e['max_support_q'] for e in alternatives)):
        return None
    ordered=sorted(alternatives,key=lambda e:e['column'])
    if max(p['column'] for p in ordered[0]['placements'])>=min(p['column'] for p in ordered[1]['placements']):
        return None
    return {'excluded_columns':removed,'excluded_mismatch_q':mismatch['support_q'],
            'core_q20_matches':core['q20_matches'],
            'gap_support_ranges':[[e['min_support_q'],e['max_support_q']] for e in alternatives]}


def supported_clipped_terminal_gap(overlap):
    """짧은 저품질 말단 Gap을 제외해도 단일 Gap 중심이 남을 때의 제한적 허용.

    실제 ACE에서 확인한 말단 제외와 같은 염기 안의 동점 Gap 이동만
    인정한다. 중간 정렬·염기·Q는 바꾸지 않는다. 반대 방향 Gap 두 개가
    모두 남는 조건, Q30 충돌, 5열을 넘는 제외에는 적용하지 않는다.
    제외되는 일치 염기는 모두 양쪽 Q20 지지가 있어야 하며, 중심에도
    양쪽 Q20 일치 30 bp 이상이 남아야 한다. 실제 성공·실패 사례로
    보정한 범위이며 실제 조립기의 내부 규칙을 복원한 것은 아니다.
    """
    if not overlap:
        return None
    core = overlap.get('core_alignment')
    if (not core or core['connection'] != overlap['connection']
            or core['reverse_orientation'] != overlap['reverse_orientation']
            or overlap['connection'] not in ('F → R', 'R → F')
            or overlap['junction_unaligned'] != 0 or overlap['junction_q20'] != 0
            or overlap['gaps'] != 2 or core['gaps'] != 1
            or not overlap.get('opposing_gap_pair')):
        return None
    for item in (overlap, core):
        if (not MIN_OVERLAP_BASES <= item['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
                or item['gap_identity'] < MIN_GAP_IDENTITY
                or item['q20_matches'] < MIN_CLIPPED_CORE_Q20_MATCHES
                or item['mismatches'] or item['ambiguous'] or item['q20_base_conflicts']
                or item['q20_gap_conflicts'] != 1 or item['longest_gap'] != 1
                or item['junction_unaligned'] > MAX_CORE_TRIM_COLUMNS
                or item['junction_q20'] > MAX_CORE_TRIM_COLUMNS):
            return None
    removed = len(overlap['markers']) - len(core['markers'])
    if not 1 <= removed <= MAX_CORE_TRIM_COLUMNS:
        return None
    # 말단에서 Gap 이외에 제외되는 일치는 모두 양쪽 Q20 지지가 있어야 한다.
    # 같은 서열 모양이라도 그 바깥 일치가 저품질이면 이 예외를 적용하지 않는다.
    excluded_matches = overlap['paired_bases'] - core['paired_bases']
    if (excluded_matches < 1
            or overlap['q20_matches'] - core['q20_matches'] != excluded_matches
            or core['junction_q20'] != core['junction_unaligned']):
        return None
    original, retained = overlap['events'], core['events']
    if len(original) != 2 or len(retained) != 1:
        return None
    def signature(e):
        return tuple(e[k] for k in ('kind', 'f_position', 'r_position', 'support_q'))
    if (signature(retained[0]) not in [signature(e) for e in original]
            or not 20 <= retained[0]['support_q'] < CORE_CONFLICT_QUALITY_LIMIT):
        return None
    excluded = next(e for e in original if signature(e) != signature(retained[0]))
    if excluded['kind'] not in ('F Gap', 'R Gap') or excluded['support_q'] >= 20:
        return None
    for role in ('forward', 'reverse'):
        if not (overlap[role+'_start'] <= core[role+'_start']
                < core[role+'_end'] <= overlap[role+'_end']):
            return None
    alternative = next((e for e in overlap.get('equivalent_gap_support', [])
                        if e['column'] == excluded['column'] and e['kind'] == excluded['kind']), None)
    if not alternative or alternative['max_support_q'] >= CORE_CONFLICT_QUALITY_LIMIT:
        return None
    # 말단의 동일 염기 안에서만 Gap을 옮겨 중심 정렬 문자열을 대조한다.
    # 제외할 Gap이 중심에 남는 배치나 다른 내부 재배치는 허용하지 않는다.
    key = 'aligned_f' if excluded['kind'] == 'F Gap' else 'aligned_r'
    other = 'aligned_r' if key == 'aligned_f' else 'aligned_f'
    size = len(core['markers'])
    for placement in alternative['placements']:
        at = placement['column'] - 1
        candidate = list(overlap[key])
        candidate.pop(excluded['column'] - 1)
        candidate.insert(at, '-')
        candidate = ''.join(candidate)
        for left in range(removed + 1):
            right = left + size
            if (not left <= at < right
                    and candidate[left:right] == core[key]
                    and overlap[other][left:right] == core[other]):
                return {'excluded_columns': removed,
                        'excluded_gap_support_q': excluded['support_q'],
                        'equivalent_gap_max_q': alternative['max_support_q'],
                        'gap_shift_columns': abs(at - excluded['column'] + 1),
                        'core_paired_bases': core['paired_bases'],
                        'core_alignment_columns': size,
                        'core_q20_matches': core['q20_matches'],
                        'excluded_q20_matches': excluded_matches,
                        'remaining_gap_support_q': retained[0]['support_q'],
                        'core_junction_q20': core['junction_q20']}
    return None


def longest_supported_gap_run(events, quality):
    """같은 방향에서 품질 기준을 충족하는 연속 Gap 열 수의 최댓값."""
    longest = run = 0
    previous_kind = previous_column = None
    for event in events:
        if event['kind'] in ('F Gap', 'R Gap') and event['support_q'] >= quality:
            run = run + 1 if event['kind'] == previous_kind and event['column'] == previous_column + 1 else 1
            longest = max(longest, run)
            previous_kind, previous_column = event['kind'], event['column']
        else:
            run = 0
            previous_kind = previous_column = None
    return longest


def _supported_terminal_q20_gap_core_one(overlap):
    """동점 Gap 배치와 짧은 말단 제외로 단일 Gap 중심이 남는 제한적 허용.

    두 Gap은 Q20 지지를 갖는 동점 배치가 있어야 하고, 같은 염기 안에서
    각각 Q10~29의 최소 지지를 가져야 한다. 제외할 Gap의 최소 지지는 Q20
    이상으로 유지되어야 한다. 중심에 단염기 Gap 하나만 남으며
    두 정렬 문자열이 말단 제외·동점 Gap 이동만으로 대응해야 한다.
    내부 불일치·새 Gap·긴 제외를 허용하지 않는다. 단일 Gap 자체의 높은
    Q만으로 거절하지 않는 기존 기준을 이 좁은 중심 비교에 재사용한다.
    """
    if not overlap:
        return None
    core = overlap.get('core_alignment')
    if (not core or core.get('connection') != overlap.get('connection')
            or core.get('reverse_orientation') != overlap.get('reverse_orientation')
            or overlap.get('connection') not in ('F → R', 'R → F')
            or overlap.get('junction_unaligned') != 0 or overlap.get('junction_q20') != 0
            or overlap.get('gaps') != 2 or core.get('gaps') != 1
            or not overlap.get('opposing_gap_pair')):
        return None
    for item in (overlap, core):
        if (not MIN_OVERLAP_BASES <= item.get('paired_bases', 0) <= MAX_SHORT_GAP_PAIR_BASES
                or item.get('gap_identity', 0) < MIN_GAP_IDENTITY
                or item.get('q20_matches', 0) < MIN_CLIPPED_CORE_Q20_MATCHES
                or item.get('mismatches') or item.get('ambiguous') or item.get('q20_base_conflicts')
                or item.get('longest_gap') != 1
                or item.get('junction_unaligned', MAX_CORE_TRIM_COLUMNS + 1) > MAX_CORE_TRIM_COLUMNS
                or item.get('junction_q20', MAX_CORE_TRIM_COLUMNS + 1) > MAX_CORE_TRIM_COLUMNS):
            return None
    removed = len(overlap['markers']) - len(core['markers'])
    if not 1 <= removed <= MAX_CORE_TRIM_COLUMNS:
        return None
    original, retained = overlap['events'], core['events']
    if len(original) != 2 or len(retained) != 1:
        return None
    def signature(event):
        return tuple(event[k] for k in ('kind', 'f_position', 'r_position', 'support_q'))
    if signature(retained[0]) not in [signature(e) for e in original]:
        return None
    excluded = next(e for e in original if signature(e) != signature(retained[0]))
    alternatives = {e['column']: e for e in overlap.get('equivalent_gap_support', [])}
    if (set(alternatives) != {e['column'] for e in original}
            or any(not SHORT_GAP_MIN_SUPPORT_Q <= e['min_support_q'] < SHORT_GAP_MAX_SUPPORT_Q
                   or e['max_support_q'] < 20 for e in alternatives.values())):
        return None
    core_alternatives = core.get('equivalent_gap_support', [])
    if (len(core_alternatives) != 1
            or not SHORT_GAP_MIN_SUPPORT_Q <= core_alternatives[0]['min_support_q'] < SHORT_GAP_MAX_SUPPORT_Q):
        return None
    for role in ('forward', 'reverse'):
        if not (overlap[role+'_start'] <= core[role+'_start'] < core[role+'_end'] <= overlap[role+'_end']):
            return None
    alternative = alternatives[excluded['column']]
    if alternative['min_support_q'] < 20:
        return None
    key = 'aligned_f' if excluded['kind'] == 'F Gap' else 'aligned_r'
    other = 'aligned_r' if key == 'aligned_f' else 'aligned_f'
    size = len(core['markers'])
    for placement in alternative['placements']:
        at = placement['column'] - 1
        candidate = list(overlap[key])
        candidate.pop(excluded['column'] - 1)
        candidate.insert(at, '-')
        candidate = ''.join(candidate)
        for left in range(removed + 1):
            right = left + size
            if (not left <= at < right and candidate[left:right] == core[key]
                    and overlap[other][left:right] == core[other]):
                return {'excluded_columns': removed, 'excluded_gap_support_q': excluded['support_q'],
                        'gap_equivalent_min_q': [e['min_support_q'] for e in alternatives.values()],
                        'core_paired_bases': core['paired_bases'], 'core_q20_matches': core['q20_matches'],
                        'core_gap_support_q': retained[0]['support_q'],
                        'core_gap_equivalent_min_q': core_alternatives[0]['min_support_q'],
                        'core_junction_unaligned': core['junction_unaligned'],
                        'core_junction_q20': core['junction_q20']}
    return None


def supported_terminal_q20_gap_core(overlap):
    """기본 보수적 정렬과 같은 최고 점수의 동점 후보를 제한적으로 대조한다.

    기본 정렬과 Q는 유지한다. 후보별로 같은 read 위치·말단 제외·품질
    요건을 모두 다시 확인하며 점수가 낮은 정렬을 골라 통과시키지 않는다.
    """
    if not overlap:
        return None
    cores = [overlap.get('core_alignment')] + overlap.get('tied_core_alignments', [])
    for index, core in enumerate(cores):
        candidate = {**overlap, 'core_alignment': core}
        evidence = _supported_terminal_q20_gap_core_one(candidate)
        if evidence:
            return {**evidence, 'used_tied_core': index > 0,
                    'core_alignment': core, 'core_score': core['score']}
    return None


def _gap_signature_v24(e):
    """절단 후 read 좌표와 보수적인 지지 품질로 Gap을 식별한다."""
    return tuple(e[k] for k in ('kind', 'f_position', 'r_position', 'support_q'))

def _equivalent_clip_matches_v24(overlap,core,excluded,allowed_left):
    """동일 염기 안의 동점 Gap 이동과 말단 제외만으로 중심이 대응하는지 확인."""
    size=len(core['markers']);alternatives={g['column']:g for g in overlap['equivalent_gap_support']}
    all_events=overlap['events']
    if any(e['column'] not in alternatives for e in all_events):return []
    count=1
    for e in all_events:count*=len(alternatives[e['column']]['placements'])
    if count>MAX_EQUIVALENT_GAP_PLACEMENTS:return []
    valid=[]
    for placements in product(*(alternatives[e['column']]['placements'] for e in all_events)):
        strings={k:list(overlap[k]) for k in ('aligned_f','aligned_r')}
        for e,p in zip(all_events,placements):
            key='aligned_f' if e['kind']=='F Gap' else 'aligned_r'
            strings[key].pop(e['column']-1);strings[key].insert(p['column']-1,'-')
        excluded_placements=[p for e,p in zip(all_events,placements) if e in excluded]
        for left in allowed_left:
            if (all(''.join(strings[k])[left:left+size]==core[k] for k in strings)
                    and all(not left<p['column']<=left+size for p in excluded_placements)):
                valid.append({'left':left,'right':len(overlap['markers'])-size-left,
                              'placements':excluded_placements})
    return valid

def supported_ambiguous_terminal_gap(overlap):
    """품질 범위가 모호한 말단 Gap 한 개를 제외한 단일 Gap 중심의 제한적 허용.

    같은 원본 read 구간과 점수의 Gap 위치를 비교하고, 남은 Gap 바깥에
    연속 Q20 지지가 있을 때만 적용한다. 실제 조립 사례로 보정한 예측이다.
    """
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or core.get('connection')!=overlap.get('connection')
            or core.get('reverse_orientation')!=overlap.get('reverse_orientation')
            or overlap.get('connection') not in ('F → R','R → F')
            or overlap['junction_unaligned'] or overlap['gaps']!=2 or core['gaps']!=1
            or not overlap.get('opposing_gap_pair')):return None
    for o in (overlap,core):
        if (not MIN_OVERLAP_BASES<=o['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                or o['gap_identity']<MIN_GAP_IDENTITY or o['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
                or o['mismatches'] or o['ambiguous'] or o['q20_base_conflicts'] or o['longest_gap']!=1
                or o['junction_unaligned']>MAX_CORE_TRIM_COLUMNS or o['junction_q20']>MAX_CORE_TRIM_COLUMNS):return None
    removed=len(overlap['markers'])-len(core['markers'])
    if not 1<=removed<=MAX_CORE_TRIM_COLUMNS:return None
    orig=overlap['events'];ret=core['events']
    if len(orig)!=2 or len(ret)!=1:return None
    main={_equivalent_gap_source_key(overlap,g):g for g in overlap['equivalent_gap_support']}
    central={_equivalent_gap_source_key(core,g):g for g in core['equivalent_gap_support']}
    shared=set(main)&set(central)
    if len(main)!=2 or len(central)!=1 or len(shared)!=1:return None
    if central[next(iter(shared))]['min_support_q']<20:return None
    excluded=next(g for k,g in main.items() if k not in shared)
    exc=next(e for e in orig if e['column']==excluded['column']);rng=excluded
    if not rng or not rng['min_support_q']<20<=rng['max_support_q']:return None
    retained=ret[0];side='left' if retained['column']<len(core['markers'])-retained['column']+1 else 'right'
    if core['gap_outer_q20_anchors'][side] < MIN_FLANKED_GAP_Q20_ANCHOR:return None
    matches=_equivalent_clip_matches_v24(overlap,core,[exc],(0,removed))
    if not matches:return None
    return {'removed':removed,'excluded':exc,'range':[rng['min_support_q'],rng['max_support_q']],
            'retained_outer_q20_run':core['gap_outer_q20_anchors'][side],'core':core,'matches':matches}

def _unresolved_two_gap_core_one(overlap):
    """양끝을 제외해도 강한 Gap과 품질이 모호한 반대 Gap이 함께 남는지 검사."""
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or core.get('connection')!=overlap.get('connection')
            or core.get('reverse_orientation')!=overlap.get('reverse_orientation')
            or overlap.get('connection') not in ('F → R','R → F')
            or overlap['junction_unaligned'] or overlap['gaps']!=4 or core['gaps']!=2
            or not core.get('opposing_gap_pair')):return None
    for o in (overlap,core):
        if (not MIN_OVERLAP_BASES<=o['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                or o['gap_identity']<MIN_GAP_IDENTITY or o['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
                or o['mismatches'] or o['ambiguous'] or o['q20_base_conflicts'] or o['longest_gap']!=1):return None
    if core['opposing_gap_pair']['between_q20_run']>=MIN_MIXED_GAP_Q20_RUN:return None
    ranges=core['equivalent_gap_support']
    if (len(ranges)!=2 or {g['kind'] for g in ranges}!={'F Gap','R Gap'}
            or sum(g['min_support_q']>=30 for g in ranges)!=1
            or sum(g['min_support_q']<10 and 20<=g['max_support_q']<30 for g in ranges)!=1):return None
    removed=len(overlap['markers'])-len(core['markers']);size=len(core['markers'])
    if not 2<=removed<=2*LOW_QUALITY_END_COLUMNS:return None
    orig=overlap['events'];ret=core['events']
    if len(orig)!=4 or len(ret)!=2:return None
    main={_equivalent_gap_source_key(overlap,g):g for g in overlap['equivalent_gap_support']}
    central={_equivalent_gap_source_key(core,g):g for g in core['equivalent_gap_support']}
    shared=set(main)&set(central)
    if len(shared)!=2:return None
    exc=[e for e in orig if e['column'] in {g['column'] for k,g in main.items() if k not in shared}]
    if len(exc)!=2:return None
    alts={g['column']:g for g in overlap['equivalent_gap_support']}
    if any(e['column'] not in alts or alts[e['column']]['max_support_q']>=20 for e in exc):return None
    matches=_equivalent_clip_matches_v24(overlap,core,exc,range(1,removed))
    for match in matches:
        left=match['left']
        if (sum(p['column']<=left for p in match['placements'])==1
                and sum(p['column']>left+size for p in match['placements'])==1):
            return {'removed_left':left,'removed_right':removed-left,'core':core,'matches':matches}
    return None

def unresolved_two_gap_core(overlap):
    """상한 이내의 동점 보수적 정렬 후보에서 불안정한 Gap 쌍을 찾는다."""
    if not overlap:return None
    for core in [overlap.get('core_alignment')]+overlap.get('tied_complex_core_alignments',[]):
        if core:
            e=_unresolved_two_gap_core_one({**overlap,'core_alignment':core})
            if e:return e
    return None

def vulnerable_terminal_gap_correction(overlap):
    """기존 말단 보정의 잔여 Gap 바깥에 Q20 연속 일치가 거의 없는지 확인."""
    if not overlap:return None
    correction=supported_terminal_q20_gap_core(overlap)
    if not correction:return None
    core=correction['core_alignment'];orig=overlap['events'];ret=core['events']
    if len(orig)!=2 or len(ret)!=1:return None
    retained=ret[0];excluded=next((e for e in orig if _gap_signature_v24(e)!=_gap_signature_v24(retained)),None)
    if not excluded:return None
    side='left' if retained['column']<len(core['markers'])-retained['column']+1 else 'right'
    outer=core['gap_outer_q20_anchors'][side]
    # 잔여 Gap 바깥의 연속 Q20 지지가 0~1 bp면 기존 보정을 그대로 허용하지 않는다.
    if outer>1:return None
    if side=='left' and excluded['column']<retained['column']:return None
    if side=='right' and excluded['column']>retained['column']+(len(overlap['markers'])-len(core['markers'])):return None
    return {'side':side,'outer':outer,'correction':correction}


def stable_mixed_short_pair(overlap):
    """동점 Gap 배치에서도 지속되는 짧고 품질이 혼합된 Gap 쌍을 확인."""
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or core.get('connection')!=overlap.get('connection')
            or core.get('reverse_orientation')!=overlap.get('reverse_orientation')
            or overlap.get('connection') not in ('F → R','R → F')):return None
    pair=overlap.get('opposing_gap_pair');corepair=core.get('opposing_gap_pair')
    if not pair or not corepair or max(pair['between_q20_run'],corepair['between_q20_run'])>=MIN_MIXED_GAP_Q20_RUN:return None
    for item in (overlap,core):
        if (not MIN_OVERLAP_BASES<=item['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
            or item['gaps']!=2 or item['longest_gap']!=1 or item['mismatches'] or item['ambiguous']
            or item['junction_unaligned'] or item['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES):return None
    fields=('forward_start','forward_end','reverse_start','reverse_end')
    if any(overlap[k]!=core[k] for k in fields):return None
    groups=[]
    for item in (overlap,core):
        ranges=item['equivalent_gap_support']
        if (len(ranges)!=2 or sum(g['min_support_q']>=30 for g in ranges)!=1
                or sum(g['min_support_q']<10 and 20<=g['max_support_q']<30 for g in ranges)!=1):return None
        groups.append({_equivalent_gap_source_key(item,g) for g in ranges})
    if groups[0]!=groups[1]:return None
    return {'between_q20_run':pair['between_q20_run'],'support_ranges':[(g['min_support_q'],g['max_support_q']) for g in overlap['equivalent_gap_support']]}

def supported_two_ends_single_core(overlap):
    """두 말단의 모호한 Gap을 제외한 단일 Gap 중심의 제한적 허용."""
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or core.get('connection')!=overlap.get('connection')
            or core.get('reverse_orientation')!=overlap.get('reverse_orientation')
            or overlap.get('connection') not in ('F → R','R → F')
            or overlap['junction_unaligned'] or overlap['gaps']!=3 or core['gaps']!=1):return None
    for item in (overlap,core):
        if (not MIN_OVERLAP_BASES<=item['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
                or item['gap_identity']<MIN_GAP_IDENTITY or item['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
                or item['mismatches'] or item['ambiguous'] or item['q20_base_conflicts'] or item['longest_gap']!=1):return None
    main={_equivalent_gap_source_key(overlap,g):g for g in overlap['equivalent_gap_support']}
    central={_equivalent_gap_source_key(core,g):g for g in core['equivalent_gap_support']}
    shared=set(main)&set(central)
    if len(main)!=3 or len(central)!=1 or len(shared)!=1 or central[next(iter(shared))]['min_support_q']<30:return None
    exc=[e for e in overlap['events'] if e['column'] in {g['column'] for k,g in main.items() if k not in shared}]
    if len(exc)!=2:return None
    ranges=[g for k,g in main.items() if k not in shared]
    if (sum(g['min_support_q']<10 and g['max_support_q']<20 for g in ranges)!=1
            or sum(g['min_support_q']<10 and 20<=g['max_support_q']<30 for g in ranges)!=1
            or min(core['gap_outer_q20_anchors'].values())<MIN_FLANKED_GAP_Q20_ANCHOR):return None
    removed=len(overlap['markers'])-len(core['markers']);size=len(core['markers'])
    if not 2<=removed<=2*MAX_CORE_TRIM_COLUMNS:return None
    matches=_equivalent_clip_matches_v24(overlap,core,exc,range(1,removed))
    for x in matches:
        if (max(x['left'],x['right'])<=MAX_CORE_TRIM_COLUMNS
                and sum(p['column']<=x['left'] for p in x['placements'])==1
                and sum(p['column']>x['left']+size for p in x['placements'])==1):
            return {'removed_left':x['left'],'removed_right':x['right'],'core':core,'ranges':[(g['min_support_q'],g['max_support_q']) for g in ranges]}
    return None


def persistent_moderate_bidirectional_gaps(overlap):
    """Q20 지지가 과반인 긴 겹침에 두 방향의 반복 Gap이 유지되는지 확인.

    연속 Gap은 한 구간으로 묶고, 구간 안 Q10 이상 지지가 있는 경우만 센다.
    두 비교에서 동일 read 좌표·품질의 Gap 구간이 F/R 각각 두 곳 이상
    유지될 때만 적용한다. 긴 저품질 겹침의 별도 허용 영역에는 적용하지 않는다.
    """
    if not overlap:
        return None
    core = overlap.get('core_alignment')
    if (not core or overlap.get('connection') not in ('F → R', 'R → F')
            or core.get('connection') != overlap.get('connection')
            or core.get('reverse_orientation') != overlap.get('reverse_orientation')):
        return None
    collected = []
    for item in (overlap, core):
        fraction = (item['q20_matches'] + item['q20_conflicts']) / max(1, len(item['markers']))
        if item['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES or fraction < LONG_OVERLAP_MAX_Q20_FRACTION:
            return None
        regions = []
        for e in item['events']:
            if e['kind'] not in ('F Gap', 'R Gap'):
                continue
            if regions and regions[-1][-1]['kind'] == e['kind'] and regions[-1][-1]['column'] + 1 == e['column']:
                regions[-1].append(e)
            else:
                regions.append([e])
        groups = {'F': set(), 'R': set()}
        for region in regions:
            if max(e['support_q'] for e in region) >= SHORT_GAP_MIN_SUPPORT_Q:
                groups[region[0]['kind'][0]].add(tuple(tuple(e[k] for k in ('kind','f_position','r_position','support_q')) for e in region))
        collected.append(groups)
    counts = {role: len(collected[0][role] & collected[1][role]) for role in ('F','R')}
    if min(counts.values()) < MIN_BIDIRECTIONAL_GAP_REGIONS:
        return None
    return {'persistent_gap_regions': counts, 'min_support_q': SHORT_GAP_MIN_SUPPORT_Q,
            'q20_supported_fraction': (overlap['q20_matches']+overlap['q20_conflicts']) / max(1,len(overlap['markers']))}


def persistent_strong_gap_and_adjacent_mismatches(overlap):
    """긴 겹침의 반복 Gap과 연속 염기 차이가 같은 read 위치에 남는지 확인.

    긴 겹침의 양쪽 Q20 지지가 절반 이상이고 기본·보수적 정렬이 같은
    방향과 연결을 나타내야 한다. 기본 정렬에 Q30 이상 Gap 세 구간이
    양쪽 방향에 걸쳐 있으며, 두 정렬 모두에 동점 배치 전 범위가 Q30
    이상인 양방향 Gap과 바로 이웃한 두 Q20 염기 불일치가 유지되는 경우다.
    보수적 정렬이 말단을 5열 이내 제외하면 빠진 고품질 Gap이 실제 그
    말단의 동일 read 위치와 겹치는지도 검사한다. 반복 염기에서 동점인
    Gap은 선택된 위치 하나가 아닌 가능한 위치 집합으로 비교한다.
    제공된 실측으로 보완한 제한적 검사이며 조립기 내부 규칙은 아니다.
    """
    if not overlap:
        return None
    core = overlap.get('core_alignment')
    if (not core or overlap.get('connection') not in ('F → R', 'R → F')
            or core.get('connection') != overlap.get('connection')
            or core.get('reverse_orientation') != overlap.get('reverse_orientation')):
        return None
    for item in (overlap, core):
        fraction = (item['q20_matches'] + item['q20_conflicts']) / max(1, len(item['markers']))
        if item['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES or fraction < LONG_OVERLAP_MAX_Q20_FRACTION:
            return None
    left = [core[f'{role}_start'] - overlap[f'{role}_start'] for role in ('forward', 'reverse')]
    right = [overlap[f'{role}_end'] - core[f'{role}_end'] for role in ('forward', 'reverse')]
    removed = len(overlap['markers']) - len(core['markers'])
    if (min(left + right) < 0 or (any(left) and any(right))
            or not 0 <= removed <= MAX_CORE_TRIM_COLUMNS or max(left + right) > MAX_CORE_TRIM_COLUMNS
            or (removed == 0 and any(left + right))
            or (removed > 0 and not any(left + right))):
        return None
    gap_sets, mismatch_sets = [], []
    for item in (overlap, core):
        gaps = {_equivalent_gap_source_key(item, gap): gap
                for gap in item['equivalent_gap_support'] if gap['min_support_q'] >= CORE_CONFLICT_QUALITY_LIMIT}
        mismatches = {(event['f_position'], event['r_position'], event['support_q']): event
                      for event in item['events']
                      if event['kind'] == '염기 불일치' and event['support_q'] >= 20}
        gap_sets.append(gaps)
        mismatch_sets.append(mismatches)
    shared = set(gap_sets[0]) & set(gap_sets[1])
    if (len(gap_sets[0]) < 3 or len(shared) < 2
            or not {'F Gap', 'R Gap'} <= {key[0] for key in shared}):
        return None
    common_mismatches = set(mismatch_sets[0]) & set(mismatch_sets[1])
    adjacent = set()
    for first in common_mismatches:
        f, r, _ = first
        for second in common_mismatches:
            if (second[0] == f + 1 and second[1] == r + 1
                    and all(mismatch_sets[i][second]['column'] == mismatch_sets[i][first]['column'] + 1
                            for i in (0, 1))):
                adjacent.update((first, second))
    if not adjacent:
        return None
    # 주 정렬에서 빠진 Gap이 단순히 내부에서 재배치된 것은 아닌지 원본 절단 read 좌표로 대조한다.
    excluded = []
    for key in set(gap_sets[0]) - set(gap_sets[1]):
        kind, positions = key
        axis = 'reverse' if kind == 'F Gap' else 'forward'
        if any(pos <= core[f'{axis}_start'] or pos > core[f'{axis}_end'] for pos in positions):
            excluded.append(key)
    if (removed and not excluded) or (not removed and len(shared) < 3):
        return None
    def gap_record(key):
        gap = gap_sets[0][key]
        event = next(e for e in overlap['events'] if e['column'] == gap['column'])
        return {'kind': gap['kind'], 'min_support_q': gap['min_support_q'],
                'max_support_q': gap['max_support_q'], 'aligned_read_positions': list(key[1]),
                'main_event': event}
    return {'shared_gaps': [gap_record(key) for key in sorted(shared)],
            'excluded_terminal_gaps': [gap_record(key) for key in sorted(excluded)],
            'adjacent_mismatch_events': [mismatch_sets[0][key] for key in sorted(adjacent)],
            'main_high_q_gap_count': len(gap_sets[0]),
            'core_excluded_columns': removed,
            'position_convention': '1-based trimmed and oriented read positions'}


def persistent_short_gap_mismatch(overlap):
    """두 정렬에 반복되는 같은 방향 Gap과 품질 지지 염기 불일치를 찾는다.

    짧은 연결의 단염기 Gap 세 구간 이상과 Q20 이상 염기 불일치가 모두
    같은 read 좌표에서 유지될 때만 적용한다. 반대 방향 Gap 조합, 긴
    겹침, 한두 Gap, 보수적 정렬에서 해소되는 차이는 이 검사로 제한하지
    않는다. Q가 낮은 Gap을 버려 전체 충돌 비율만 낮아지는 경우를 보완한다.
    실제 실패 ACE를 참고한 경험적 검사이며 조립기의 내부 규칙은 아니다.
    """
    if not overlap:
        return None
    core = overlap.get('core_alignment')
    if (not core or overlap.get('connection') not in ('F → R', 'R → F')
            or core.get('connection') != overlap.get('connection')
            or core.get('reverse_orientation') != overlap.get('reverse_orientation')):
        return None
    gap_sets, mismatch_sets = [], []
    def signature(event):
        return tuple(event[k] for k in ('kind', 'f_position', 'r_position', 'support_q'))
    for item in (overlap, core):
        if (not MIN_OVERLAP_BASES <= item.get('paired_bases', 0) <= MAX_SHORT_GAP_PAIR_BASES
                or item.get('longest_gap') != 1):
            return None
        gaps = [e for e in item.get('events', []) if e['kind'] in ('F Gap', 'R Gap')]
        if len(gaps) < MIN_PERSISTENT_SHORT_GAP_REGIONS or len({e['kind'] for e in gaps}) != 1:
            return None
        mismatches = [e for e in item.get('events', [])
                      if e['kind'] == '염기 불일치' and e['support_q'] >= 20]
        if not mismatches:
            return None
        gap_sets.append({signature(e) for e in gaps})
        mismatch_sets.append({signature(e) for e in mismatches})
    common_gaps = gap_sets[0] & gap_sets[1]
    common_mismatches = mismatch_sets[0] & mismatch_sets[1]
    if len(common_gaps) < MIN_PERSISTENT_SHORT_GAP_REGIONS or not common_mismatches:
        return None
    return {'gap_direction': next(iter(common_gaps))[0],
            'persistent_gap_regions': len(common_gaps),
            'persistent_q20_mismatches': len(common_mismatches),
            'mismatch_support_q': sorted(e[3] for e in common_mismatches),
            'main_gap_regions': len(gap_sets[0]), 'core_gap_regions': len(gap_sets[1]),
            'paired_bases': overlap['paired_bases'], 'core_paired_bases': core['paired_bases']}


def _same_alignment_span(a,b):
    """서로 다른 점수로 계산해도 양끝·방향·Gap 배치가 같은지 확인한다."""
    return all(a.get(k)==b.get(k) for k in ('connection','reverse_orientation',
        'forward_start','forward_end','reverse_start','reverse_end','aligned_f','aligned_r'))

def _supported_flanked_mixed_gap_pair_one(overlap):
    """중간 연속 지지는 짧아도 두 바깥 구간이 지지하는 혼합 품질 Gap 쌍.

    주 정렬과 보수적 정렬의 좌표·문자열이 같고 미정렬 연결 끝이 없어야 한다.
    두 단염기 Gap 중 하나는 모든 동점 배치에서 Q20 미만이며 Q10 지지 배치가
    있고, 다른 하나는 가장 약한 동점 배치가 Q20~29여야 한다. 양쪽 바깥에
    각각 연속 Q20 일치 5 bp, 전체 Q20 일치 30 bp를 요구한다. 기존 품질
    충돌·일치율·Gap 크기 제한은 그대로 검사한다. 실제 합의서열 Q는 입력하지 않는다.
    """
    if not overlap:return None
    core=overlap.get('core_alignment')
    if not core or not _same_alignment_span(overlap,core):return None
    if (not MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES or overlap['gaps']!=2
        or overlap['longest_gap']!=1 or overlap['mismatches'] or overlap['ambiguous']
        or overlap['gap_identity']<MIN_GAP_IDENTITY
        or overlap['q20_base_conflicts'] or overlap['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
        or overlap['junction_unaligned'] or overlap['junction_q20']
        or overlap['connection'] not in ('F → R','R → F')
        or min(overlap['gap_outer_q20_anchors'].values())<MIN_FLANKED_GAP_Q20_ANCHOR):return None
    gaps=overlap['equivalent_gap_support']
    if len(gaps)!=2 or {e['kind'] for e in gaps}!={'F Gap','R Gap'}:return None
    weak=[e for e in gaps if e['max_support_q']<20 and e['max_support_q']>=SHORT_GAP_MIN_SUPPORT_Q]
    strong=[e for e in gaps if 20<=e['min_support_q']<SHORT_GAP_MAX_SUPPORT_Q]
    if len(weak)!=1 or len(strong)!=1:return None
    return dict(outer_q20_anchors=overlap['gap_outer_q20_anchors'],
                q20_matches=overlap['q20_matches'],
                equivalent_support_ranges=[[e['min_support_q'],e['max_support_q']] for e in gaps])

def supported_flanked_mixed_gap_pair(overlap):
    """두 점수의 최고 동점 배치가 같은 경우만 제한적으로 비교한다."""
    result=_supported_flanked_mixed_gap_pair_one(overlap)
    if result:
        return {**result,'used_tied_alignment':False}
    for pair in (overlap or {}).get('tied_flanked_gap_alignments',[]):
        candidate={**pair['main'],'core_alignment':pair['core']}
        result=_supported_flanked_mixed_gap_pair_one(candidate)
        if result:
            return {**result,'used_tied_alignment':True,'alignment':pair['main'],'core_alignment':pair['core']}
    return None

def persistent_short_terminal_gap_chain(overlap):
    """짧은 겹침 양끝에 걸쳐 유지되는 복수 방향 Gap과 약한 말단 지지.

    서로 다른 두 점수에서도 같은 위치에 남는 단염기 Gap 세 구간 이상을
    확인한다. 두 바깥 길이가 각각 12열 이내이고 양방향 Gap, Q20 지지와
    Q10 미만 동점 Gap 배치가 동반될 때만 적용한다. 내부의 여러 저품질 Gap을
    일괄 배제하지 않으며, 긴 겹침이나 말단 제외로 단순해진 중심은 대상이 아니다.
    """
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or not _same_alignment_span(overlap,core)
        or not MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
        or overlap['mismatches'] or overlap['ambiguous'] or overlap['longest_gap']!=1
        or overlap['q20_matches']<MIN_CLIPPED_CORE_Q20_MATCHES
        or overlap['connection'] not in ('F → R','R → F')):return None
    gaps=overlap['events']
    if (len(gaps)<MIN_PERSISTENT_TERMINAL_GAP_REGIONS or {e['kind'] for e in gaps}!={'F Gap','R Gap'}
        or not any(e['support_q']>=20 for e in gaps)
        or not any(e['min_support_q']<SHORT_GAP_MIN_SUPPORT_Q for e in overlap['equivalent_gap_support'])
        or gaps[0]['column']-1>LOW_QUALITY_END_COLUMNS or len(overlap['markers'])-gaps[-1]['column']>LOW_QUALITY_END_COLUMNS):return None
    return dict(gap_regions=len(gaps),gap_support_q=[e['support_q'] for e in gaps],
                leading_columns=gaps[0]['column']-1,
                trailing_columns=len(overlap['markers'])-gaps[-1]['column'])


def _aligned_position_columns(overlap):
    """정렬 열을 1-based read 위치 쌍으로 변환해 두 배치의 같은 구간을 찾는다."""
    f=overlap['forward_start']+1;r=overlap['reverse_start']+1;columns=[]
    for a,b in zip(overlap['aligned_f'],overlap['aligned_r']):
        columns.append((f if a!='-' else None,r if b!='-' else None))
        f+=a!='-';r+=b!='-'
    return columns

def compensating_gap_conflicts(overlap):
    """가까운 반대 방향 Gap 두 개가 가리는 Q30 염기 차이의 제한적 검사.

    두 점수의 최고 정렬이 같은 방향으로 같은 read 구간을 비교할 때만 사용한다.
    보수적 정렬의 양끝이 주 정렬 안에 있고 각각 5 bp 이내로만 달라야 한다.
    12열 이내의 다른 배치에서 같은 read 염기들이 한쪽은 반대 방향 단염기
    Gap 쌍으로, 다른 쪽은 양쪽 Q30 이상 불일치 두 곳 이상으로 설명되는지
    확인한다. Gap 이동이나 추가 말단 절단만으로는 적용하지 않는다.
    실제 조립 출력 대조로 보정한 경험적 기준이며 변이·Mix·InDel을 확정하지 않는다.
    샘플명·조건명·실측 정답은 입력하지 않고 기본 정렬과 Q도 바꾸지 않는다.
    """
    if not overlap:return None
    core=overlap.get('core_alignment')
    if (not core or not MIN_OVERLAP_BASES<=overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
        or not MIN_OVERLAP_BASES<=core['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES
        or overlap['connection'] not in ('F → R','R → F')
        or overlap['mismatches'] or overlap['ambiguous'] or overlap['longest_gap']!=1
        or min(overlap['gap_identity'],core['gap_identity'])<MIN_GAP_IDENTITY
        or min(overlap['q20_matches'],core['q20_matches'])<MIN_Q20_MATCHES
        or core['q20_base_conflicts']<MIN_COMPENSATING_Q30_MISMATCHES):return None
    if any(overlap[k]!=core[k] for k in ('connection','reverse_orientation')):
        return None
    for role in ('forward','reverse'):
        left=core[role+'_start']-overlap[role+'_start']
        right=overlap[role+'_end']-core[role+'_end']
        if not (0<=left<=MAX_CORE_TRIM_COLUMNS and 0<=right<=MAX_CORE_TRIM_COLUMNS):
            return None
    main_columns=_aligned_position_columns(overlap);core_columns=_aligned_position_columns(core)
    blocks=[]
    for tag,a0,a1,b0,b1 in SequenceMatcher(a=main_columns,b=core_columns,autojunk=False).get_opcodes():
        if tag=='equal' or not (1<=a1-a0<=LOW_QUALITY_END_COLUMNS and 1<=b1-b0<=LOW_QUALITY_END_COLUMNS):continue
        main_events=[e for e in overlap['events'] if a0<e['column']<=a1]
        core_events=[e for e in core['events'] if b0<e['column']<=b1]
        high=[e for e in core_events if e['kind']=='염기 불일치' and e['support_q']>=CORE_CONFLICT_QUALITY_LIMIT]
        if (len(main_events)!=2 or {e['kind'] for e in main_events}!={'F Gap','R Gap'}
            or len(high)<MIN_COMPENSATING_Q30_MISMATCHES or any(e['kind']!='염기 불일치' for e in core_events)):continue
        # The same read bases must be consumed on both paths, not clipped away.
        if any([v[i] for v in main_columns[a0:a1] if v[i] is not None]
               !=[v[i] for v in core_columns[b0:b1] if v[i] is not None] for i in (0,1)):continue
        blocks.append(dict(main_columns=[a0+1,a1],core_columns=[b0+1,b1],
            main_gap_events=main_events,core_mismatch_events=core_events,
            q30_mismatch_events=high,q30_mismatch_count=len(high)))
    if not blocks:return None
    return dict(blocks=blocks,q30_mismatch_count=sum(x['q30_mismatch_count'] for x in blocks),
                main_gap_count=overlap['gaps'],core_gap_count=core['gaps'],
                terminal_exclusion={role:[core[role+'_start']-overlap[role+'_start'],
                                         overlap[role+'_end']-core[role+'_end']]
                                    for role in ('forward','reverse')})


def internal_low_quality_alignment(overlap):
    """낮은 품질의 내부 유사성에 비해 고품질 연결 끝이 크게 남는 경우 경고."""
    if not overlap or overlap['paired_bases']<=MAX_SHORT_GAP_PAIR_BASES:
        return None
    fraction=(overlap['q20_matches']+overlap['q20_conflicts'])/max(1,len(overlap['markers']))
    if (fraction>=INTERNAL_REVIEW_MAX_Q20_FRACTION
            or overlap['junction_q20']<=INTERNAL_REVIEW_MIN_JUNCTION_Q20):
        return None
    return {'q20_supported_fraction':fraction,'junction_q20':overlap['junction_q20'],
            'message':'낮은 품질의 내부 구간끼리 맞물린 정렬입니다. 파일 생성 여부는 단정하기 어렵고, '
                      'Contig 파일이 생성되어도 정상적인 F/R 연결로 인정하기 전에 정렬 확인이 필요합니다.'}


def predict_contig(lengths, overlap, quality_bases=None):
    """품질이 뒷받침하는 충돌과 낮은 품질의 차이를 분리해 평가한다.

    한 개의 Q20 지지 단염기 gap은 짧은 겹침에서 비율만으로 기각하지 않는다.
    연결 끝까지 정렬된 단염기 gap 쌍과 짧은 말단 제외에 제한적 비율 예외를 적용한다.
    그 밖의 복수 Q20 충돌과 Q20 염기 불일치는 기존 충돌 비율 기준을 적용한다.
    긴 일치 구간이 국소 충돌을 희석하지 않도록 충돌 집중도도 검사한다.
    Q20 유효 염기 수, 양쪽 반복 gap 검사, 말단 gap 쌍과 연속 지지는 검증용 보정이다.
    짧은 겹침에서는 저품질 gap도 포함한 반대 방향 쌍을 별도로 검토한다.
    긴 저품질 겹침은 별도의 품질·배치 검사를 모두 통과할 때만 보정한다.
    기본 판정 규칙은 공통이며, 실측 성공 확률로 환산하지 않는다.
    """
    if min(lengths) < MIN_READ_BASES:
        short = ", ".join(name for name, length in zip(("F", "R"), lengths) if length < MIN_READ_BASES)
        return {"label": "No contig", "state": "insufficient", "generated": False,
                "reasons": [f"{short}의 남은 서열이 {MIN_READ_BASES} bp 미만입니다."]}
    if quality_bases is not None and min(quality_bases) < MIN_Q20_READ_BASES:
        reasons = [f"{name}의 Q20 이상 유효 염기가 {count} bp로, "
                   f"기준 {MIN_Q20_READ_BASES} bp 미만입니다."
                   for name, count in zip(("F", "R"), quality_bases)
                   if count < MIN_Q20_READ_BASES]
        return {"label": "No contig", "state": "insufficient", "generated": False,
                "reasons": reasons}
    reasons = []
    terminal_gap_exception_applied = False
    terminal_realign_applied = False
    supported_pair = supported_short_gap_pair(overlap)
    supported_core = supported_terminal_core(overlap)
    equivalent_core = supported_equivalent_gap_core(overlap)
    clipped_gap_core = supported_clipped_terminal_gap(overlap)
    terminal_q20_core = supported_terminal_q20_gap_core(overlap)
    flanked_pair = supported_flanked_mixed_gap_pair(overlap)
    variable_pair = (overlap or {}).get('supported_variable_gap_pair')
    supported_ambiguous_end = supported_ambiguous_terminal_gap(overlap)
    if any((supported_pair, supported_core, equivalent_core, clipped_gap_core, terminal_q20_core, flanked_pair)):
        supported_ambiguous_end = None
    supported_two_ends = supported_two_ends_single_core(overlap)
    stable_mixed_pair = stable_mixed_short_pair(overlap)
    unresolved_core = unresolved_two_gap_core(overlap)
    vulnerable_core = vulnerable_terminal_gap_correction(overlap)
    if overlap is None or overlap["paired_bases"] < MIN_OVERLAP_BASES:
        reasons.append(f"연결에 필요한 겹침이 {MIN_OVERLAP_BASES} bp 미만입니다.")
    if overlap is not None:
        if overlap["gap_identity"] < MIN_GAP_IDENTITY:
            reasons.append(f"Gap 포함 일치율이 {MIN_GAP_IDENTITY:g}% 미만입니다.")
        if overlap["q20_matches"] < MIN_Q20_MATCHES:
            reasons.append(f"양쪽 Q20 이상 일치가 {MIN_Q20_MATCHES} bp 미만입니다.")
        single_indel = (overlap["q20_gap_conflicts"] == 1
                        and overlap["q20_base_conflicts"] == 0 and overlap["longest_gap"] == 1)
        terminal_gap_exception_applied = (
            overlap["q20_conflict_rate"] > MAX_Q20_CONFLICT_RATE
            and terminal_gap_pair(overlap)
        )
        terminal_realign_applied = (overlap["q20_conflict_rate"] > MAX_Q20_CONFLICT_RATE
                                    and terminal_realign_supported(overlap))
        if variable_pair:
            legacy_pair_support = any((supported_pair,equivalent_core,clipped_gap_core,terminal_q20_core,
                                       flanked_pair,supported_ambiguous_end))
            needs_pair_support = bool(short_gap_pair_reasons(overlap)) and not legacy_pair_support
            needs_rate_support = (overlap['q20_conflict_rate'] > MAX_Q20_CONFLICT_RATE
                and not any((single_indel,terminal_gap_exception_applied,terminal_realign_applied,
                             supported_pair,equivalent_core,terminal_q20_core,supported_ambiguous_end,supported_two_ends)))
            if not needs_pair_support and not needs_rate_support:
                variable_pair = None
        if (overlap['q20_conflict_rate'] <= MAX_Q20_CONFLICT_RATE or single_indel
                or terminal_gap_exception_applied or terminal_realign_applied
                or any((supported_pair, equivalent_core, clipped_gap_core, terminal_q20_core,
                        flanked_pair, supported_ambiguous_end, variable_pair))):
            supported_two_ends = None
        if (overlap["q20_conflict_rate"] > MAX_Q20_CONFLICT_RATE
                and not single_indel and not terminal_gap_exception_applied
                and not terminal_realign_applied and not supported_pair and not equivalent_core
                and not terminal_q20_core and not supported_ambiguous_end and not supported_two_ends
                and not variable_pair):
            reasons.append(f"복수 Gap 또는 염기 불일치의 Q20 충돌 비율이 {MAX_Q20_CONFLICT_RATE:.0%}를 초과합니다.")
        cluster = overlap["conflict_cluster"]
        if cluster["count"] >= MIN_CLUSTER_Q20_CONFLICTS:
            reasons.append(
                f"정렬 {cluster['start_column']}–{cluster['end_column']} 위치의 "
                f"{cluster['window_columns']}개 정렬 열 안에 Q20 충돌 "
                f"{cluster['count']}개가 집중되어 있습니다 "
                f"(기준 {MIN_CLUSTER_Q20_CONFLICTS}개 이상)."
            )
        gap_regions = overlap["q20_gap_regions"]
        if min(gap_regions.values()) >= MIN_BIDIRECTIONAL_GAP_REGIONS:
            reasons.append(
                f"Q20으로 지지되는 Gap이 F 정렬 {gap_regions['F']}구간, "
                f"R 정렬 {gap_regions['R']}구간에 반복됩니다 "
                f"(양쪽 각각 {MIN_BIDIRECTIONAL_GAP_REGIONS}구간 이상: 검증용 보정)."
            )
        if overlap["junction_q20"] > MAX_Q20_JUNCTION:
            reasons.append(f"연결 경계에 정렬되지 않은 Q20 이상 염기가 {MAX_Q20_JUNCTION} bp를 초과합니다.")
        if overlap["longest_gap"] > MAX_GAP_RUN:
            reasons.append(f"연속 Gap이 {MAX_GAP_RUN} bp를 초과합니다.")
        if (not supported_pair and not equivalent_core and not clipped_gap_core and not terminal_q20_core
                and not flanked_pair and not supported_ambiguous_end and not variable_pair):
            reasons.extend(short_gap_pair_reasons(overlap))
        variable_cluster = overlap.get('persistent_variable_gap_cluster')
        if variable_cluster:
            lo,hi = variable_cluster['q20_conflict_count_range']
            if variable_cluster.get('distributed_terminal_chain'):
                reasons.append('짧은 겹침의 양끝에 걸친 단염기 Gap 세 곳이 두 정렬의 모든 최고 점수 배치에서 '
                               f'같은 read 위치에 남고, Q20 충돌 수는 배치에 따라 {lo}–{hi}개입니다. '
                               '서로 떨어진 같은 방향 차이도 유지되어, 선택한 충돌 한 개만으로 연결을 허용하지 않습니다 (검증용 보정).')
            else:
                reasons.append('짧은 겹침에 단염기 Gap 세 곳이 두 정렬의 모든 최고 점수 배치에서 같은 read 위치에 남습니다. '
                               f'가까운 같은 방향 Gap 두 곳은 동점 배치에 따라 Q20 충돌 수를 {lo}–{hi}개로 바꾸므로, '
                               '낮은 충돌 수 한 개만으로 연결을 허용하지 않습니다 (검증용 보정).')
        if stable_mixed_pair and not any(reason.startswith('짧은 겹침에 Q20 이상 Gap과') for reason in reasons):
            reasons.append('짧은 겹침의 반대 방향 Gap 쌍은 동점 배치에 따라 충돌 Q가 달라지지만, '
                           f"두 Gap 사이 연속 Q20 일치는 {stable_mixed_pair['between_q20_run']} bp로 짧고 "
                           '보수적 정렬에도 같은 위치에 남습니다 (검증용 보정).')
        if unresolved_core:
            reasons.append('짧은 겹침의 양끝에 낮은 품질의 Gap이 더 있고, 동점 보수적 정렬에도 '
                           '양방향 Gap 쌍과 짧은 연속 Q20 일치가 남습니다. 말단 Gap을 제외해도 '
                           '남은 차이를 확인해야 합니다 (검증용 보정).')
        if vulnerable_core:
            reasons.append('말단 Gap 제외 후에도 반대쪽 Gap 바깥의 연속 Q20 일치가 '
                           f"{vulnerable_core['outer']} bp로 매우 짧습니다. 기존 말단 보정만으로 "
                           '연결을 허용하지 않습니다 (검증용 보정).')
        ambiguity = overlap.get('unstable_terminal_gap_pair')
        if ambiguity:
            bounds = ambiguity['retained_gap_support_range']
            anchors = ambiguity['best_outer_q20_anchors']
            reasons.append('양끝의 불안정한 단염기 Gap 쌍에서 동점 배치에 따라 한 Gap의 지지 Q가 '
                           f'{bounds[0]}–{bounds[1]}로 달라집니다. 모든 최고 점수 배치를 비교해도 '
                           f"바깥 연속 Q20 일치는 최대 {anchors['left']} / {anchors['right']} bp이며, "
                           '짧은 말단 제외만으로 남은 Gap의 품질 모호성이 해소되지 않습니다 (검증용 보정).')
        weak_extension = overlap.get('weak_two_end_extension')
        if weak_extension:
            clipped = weak_extension['one_gap_cores'][0]
            excluded = sum(clipped['excluded_columns'].values())
            lo, hi = weak_extension['retained_gap_support_range']
            reasons.append(f"짧은 겹침의 양끝을 {excluded}개 정렬 열 확장해도 양쪽 Q20 이상 일치는 "
                           f"{clipped['additional_q20_matches']} bp만 늘고, 보수적 비교에 남은 Gap의 "
                           f"지지 Q는 동점 배치에 따라 {lo}–{hi}입니다. 말단 확장만으로 연결을 "
                           "허용하지 않습니다 (검증용 보정).")
        terminal_chain = persistent_short_terminal_gap_chain(overlap)
        if terminal_chain:
            reasons.append('짧은 겹침 양끝에 걸쳐 반대 방향의 단염기 Gap '
                           f"{terminal_chain['gap_regions']}구간이 보수적 정렬에도 같은 위치에 남고, "
                           'Q20 지지 Gap과 Q10 미만의 동점 Gap 배치가 함께 있습니다 '
                           '(검증용 보정).')
        compensation = compensating_gap_conflicts(overlap)
        if compensation:
            reasons.append('가까운 반대 방향 단염기 Gap 두 개로 맞춘 구간을 보수적으로 비교하면, '
                           f"같은 read 염기에서 양쪽 Q30 이상 불일치 {compensation['q30_mismatch_count']}개가 "
                           '남습니다. Gap 배치만으로 강한 염기 차이를 해소한 것으로 보지 않습니다 '
                           '(검증용 보정).')
        same_direction=persistent_same_direction_gaps(overlap)
        if same_direction:
            reasons.append('같은 방향의 단염기 Gap 두 개가 짧은 말단에 반복되고, '
                           f"그 바깥 연속 Q20 일치는 {same_direction['outer_q20_run']} bp로 "
                           f'기준 {MIN_GAP_PAIR_OUTER_Q20} bp 미만입니다. 보수적 정렬에도 같은 차이가 남습니다 (검증용 보정).')
        repeated_short = persistent_short_gap_mismatch(overlap)
        if repeated_short:
            reasons.append('짧은 겹침에서 같은 방향의 단염기 Gap '
                           f"{repeated_short['persistent_gap_regions']}구간과 Q20 이상 염기 불일치 "
                           f"{repeated_short['persistent_q20_mismatches']}개가 보수적 정렬에도 "
                           '같은 read 위치에 남습니다. 전체 일치율만으로 연결을 허용하지 않습니다 '
                           '(검증용 보정).')
        moderate_gaps = persistent_moderate_bidirectional_gaps(overlap)
        if moderate_gaps:
            counts = moderate_gaps['persistent_gap_regions']
            reasons.append('양쪽 Q20 지지가 절반 이상인 긴 겹침에서 Q10 이상 지지 Gap이 '
                           f"F {counts['F']}구간, R {counts['R']}구간에 반복되고, "
                           '보수적 정렬에도 같은 read 위치에 남습니다 (검증용 보정).')
        persistent_strong = persistent_strong_gap_and_adjacent_mismatches(overlap)
        if persistent_strong:
            reasons.append('긴 겹침에서 양방향 고품질 Gap과 연속된 Q20 염기 불일치가 '
                           '보수적 정렬에서도 같은 read 위치에 남습니다. '
                           f"말단 제외 {persistent_strong['core_excluded_columns']}개 정렬 열을 포함해 "
                           '동점 Gap 배치의 품질 범위를 확인하여 전체 충돌 비율만으로 연결을 허용하지 않습니다 '
                           '(검증용 보정).')
        extension = unsupported_terminal_extension(overlap)
        if extension and not supported_core:
            reasons.append(
                f"보수적 비교보다 말단 {extension['extension_columns']}개 정렬 열을 확장했지만 "
                "양쪽 Q20 이상 일치는 늘지 않았습니다. "
                f"추가 Gap {len(extension['excluded_gap_columns'])}개 열의 지지 Q는 "
                f"최대 {extension['excluded_gap_max_q']}이고, 연결 경계에 미정렬 염기 "
                f"{overlap['junction_unaligned']} bp가 남아 있습니다 (검증용 보정)."
            )
        if unresolved_low_quality_end(overlap):
            terminal_gaps = terminal_low_quality_gap_regions(overlap)
            if terminal_gaps:
                positions = ", ".join(str(g["start_column"]) if g["start_column"] == g["end_column"]
                                      else f"{g['start_column']}–{g['end_column']}" for g in terminal_gaps)
                reasons.append(f"겹침 끝 {LOW_QUALITY_END_COLUMNS}개 정렬 열에 서로 떨어진 "
                               f"저품질 Gap {len(terminal_gaps)}구간(정렬 위치 {positions})이 있고, "
                               f"연결 경계에 미정렬 염기 {overlap['junction_unaligned']} bp가 남아 있습니다 "
                               "(검증용 보정).")
            else:
                reasons.append(f"겹침 끝 {LOW_QUALITY_END_COLUMNS}개 정렬 열에 저품질 Gap과 "
                               "염기 불일치가 함께 있고, 연결 경계의 미정렬 염기도 남아 있습니다 "
                               "(검증용 보정).")
    evidence = long_overlap_evidence(overlap)
    if (overlap is not None and overlap['paired_bases'] > MAX_SHORT_GAP_PAIR_BASES
            and evidence.get('q30_gap_run', 0) > 1
            and all(passed for name, passed in evidence['checks'].items() if name != '연속 Q30 Gap')):
        reasons.append(f"Q30 이상이 뒷받침하는 같은 방향의 Gap이 {evidence['q30_gap_run']} bp 연속되어 "
                       '긴 저품질 겹침의 허용 보정을 적용하지 않습니다 (검증용 보정).')
    if reasons and evidence["accepted"]:
        return {"label": "Contig 생성", "state": "joined", "generated": True,
                "decision_rule": "long_low_quality", "standard_reasons": reasons,
                "reasons": [
                    "긴 저품질 겹침의 별도 품질·배치 기준을 모두 통과했습니다 (검증용 보정).",
                    f"겹침 {overlap['paired_bases']} bp · 전체 일치율 {overlap['gap_identity']:.1f}% · "
                    f"정렬 점수 {overlap['score']:g} · 양쪽 Q20 일치 {overlap['q20_matches']} bp.",
                    f"양쪽 Q20 지지 비중 {evidence['q20_supported_fraction']:.1%} · "
                    f"양쪽 Q30 충돌 {evidence['q30_conflicts']}개 "
                    f"(허용 {LONG_OVERLAP_MAX_Q30_CONFLICTS}개 이하).",
                    f"연결 끝 미정렬 {overlap['junction_unaligned']} bp "
                    f"(Q20 이상 {overlap['junction_q20']} bp)로 허용 범위 안에 있습니다.",
                ]}
    if reasons:
        result = {"label": "Contig2", "state": "separate", "generated": False, "reasons": reasons}
        if overlap is not None:
            if overlap.get('unstable_terminal_gap_pair'):
                result.setdefault('rejection_evidence', {})['unstable_terminal_gap_pair'] = overlap['unstable_terminal_gap_pair']
            terminal_chain = persistent_short_terminal_gap_chain(overlap)
            if terminal_chain:
                result.setdefault('rejection_evidence', {})['persistent_short_terminal_gap_chain'] = terminal_chain
            repeated_short = persistent_short_gap_mismatch(overlap)
            if repeated_short:
                result['rejection_evidence'] = {'persistent_short_gap_mismatch': repeated_short}
            moderate_gaps = persistent_moderate_bidirectional_gaps(overlap)
            if moderate_gaps:
                result.setdefault('rejection_evidence', {})['persistent_moderate_bidirectional_gaps'] = moderate_gaps
            persistent_strong = persistent_strong_gap_and_adjacent_mismatches(overlap)
            if persistent_strong:
                result.setdefault('rejection_evidence', {})['persistent_strong_gap_and_adjacent_mismatches'] = persistent_strong
            if evidence.get('q30_gap_run', 0) > 1:
                result.setdefault('rejection_evidence', {})['q30_gap_run'] = evidence['q30_gap_run']
            compensation = compensating_gap_conflicts(overlap)
            if compensation:
                result.setdefault('rejection_evidence', {})['compensating_gap_conflicts'] = compensation
            if unresolved_core:
                result.setdefault('rejection_evidence', {})['unresolved_two_gap_core'] = unresolved_core
            if vulnerable_core:
                result.setdefault('rejection_evidence', {})['vulnerable_terminal_gap_correction'] = vulnerable_core
            if stable_mixed_pair:
                result.setdefault('rejection_evidence', {})['stable_mixed_short_pair'] = stable_mixed_pair
            if weak_extension:
                result.setdefault('rejection_evidence', {})['weak_two_end_extension'] = weak_extension
            if variable_cluster:
                result.setdefault('rejection_evidence', {})['persistent_variable_gap_cluster'] = variable_cluster
        warning=internal_low_quality_alignment(overlap)
        if warning:
            result['alignment_review']=warning
        return result
    passed = ["겹침 길이·일치율·품질·연결 경계 기준을 통과했습니다."]
    if terminal_gap_exception_applied:
        passed.append("연결 끝까지 정렬된 단염기 Gap 두 개의 방향과 말단 위치 조건으로 "
                      "충돌 비율 예외를 적용했습니다 (검증용 보정).")
        if overlap["q20_gap_regions"] == {"F": 1, "R": 1}:
            anchors = overlap["gap_outer_q20_anchors"]
            passed.append(f"첫 Gap 앞 / 마지막 Gap 뒤의 연속 Q20 일치가 "
                          f"{anchors['left']} / {anchors['right']} bp이며, "
                          f"한쪽 이상 {MIN_GAP_PAIR_OUTER_Q20} bp 기준을 충족합니다.")
    if terminal_realign_applied:
        passed.append(f"말단 {MAX_CORE_TRIM_COLUMNS}개 정렬 열 이내를 제외한 비교에서 "
                      f"염기 불일치가 해소되고 남은 Gap의 지지 Q가 {CORE_CONFLICT_QUALITY_LIMIT} 미만입니다 "
                      "(충돌 비율 예외: 검증용 보정).")
    result = {"label": "Contig 생성", "state": "joined", "generated": True, "reasons": passed}
    corrections = {}
    if variable_pair:
        corrections['supported_variable_gap_pair'] = variable_pair
        anchors=variable_pair['min_outer_q20_anchors']
        if variable_pair.get('clipped_primary'):
            lo,hi=variable_pair['excluded_columns_range']
            if variable_pair.get('stable_low_gap'):
                support=variable_pair['supported_outer_q20_anchors']
                passed.append(f'같은 점수의 말단 차이는 {lo}–{hi}개 정렬 열 이내에서 제외되고, 모든 후보에 '
                              '같은 원본 위치의 Gap 두 곳과 중심 Q20 일치가 남습니다. 같은 염기의 동점 배치에서 '
                              f"양쪽 바깥 연속 Q20 지지 {support['left']} / {support['right']} bp도 확인해 "
                              '연결을 허용했습니다 (검증용 보정).')
            else:
                passed.append(f'같은 점수의 말단 차이는 {lo}–{hi}개 정렬 열 이내에서 제외되고, 모든 후보에 '
                              '같은 원본 위치의 중간 품질 Gap 두 곳과 바깥 연속 Q20 지지가 남습니다. '
                              '특정 동점 배치만 선택하지 않고 중심 일치에 근거해 연결을 허용했습니다 (검증용 보정).')
        else:
            passed.append('모든 최고 점수의 기본·보수적 정렬에서 두 Gap의 원본 위치와 중간 품질 지지가 유지됩니다. '
                          f"추가 말단 제외 없이 연결 끝 잔여가 {variable_pair['junction_unaligned']} bp이고 바깥 연속 Q20 일치가 최소 {anchors['left']} / "
                          f"{anchors['right']} bp 남아, 혼합 품질 Gap 쌍에 제한적으로 연결을 허용했습니다 (검증용 보정).")
    if supported_two_ends:
        corrections['supported_two_ends_single_core'] = supported_two_ends
        passed.append('동점 Gap 배치에서 양끝의 짧은 차이를 제외해도 단일 Gap 중심과 양쪽 바깥 Q20 지지가 '
                      '남습니다. 제공된 실제 조립 사례에 근거해 제한적으로 연결을 허용했습니다 (검증용 보정).')
    if supported_ambiguous_end:
        corrections['supported_ambiguous_terminal_gap'] = supported_ambiguous_end
        lo, hi = supported_ambiguous_end['range']
        passed.append('동점 Gap 위치에 따라 말단 차이의 지지 Q 범위가 '
                      f"{lo}–{hi}로 달라지며, 말단을 짧게 제외한 단일 Gap 중심에 "
                      f"바깥 연속 Q20 일치 {supported_ambiguous_end['retained_outer_q20_run']} bp가 남습니다. "
                      '제공된 조립 사례에 근거해 제한적으로 연결을 허용했습니다 (검증용 보정).')
    if flanked_pair:
        corrections['supported_flanked_mixed_gap_pair'] = flanked_pair
        anchors = flanked_pair['outer_q20_anchors']
        passed.append('두 단염기 Gap이 보수적 정렬에도 같은 위치에 남지만, 동점 배치의 품질 범위와 '
                      f"양쪽 바깥 연속 Q20 일치 {anchors['left']} / {anchors['right']} bp가 확인됐습니다. "
                      '미정렬 연결 끝과 염기 불일치가 없어 짧은 Gap 쌍 제한만 보완했습니다 (검증용 보정).')
    if terminal_q20_core:
        corrections['supported_terminal_q20_gap_core'] = terminal_q20_core
        passed.append(f"말단 {terminal_q20_core['excluded_columns']}개 정렬 열을 제외하면 중심 겹침 "
                      f"{terminal_q20_core['core_paired_bases']} bp, 양쪽 Q20 일치 "
                      f"{terminal_q20_core['core_q20_matches']} bp와 단염기 Gap 한 개가 남습니다. "
                      '동일 염기 안의 동점 Gap 배치에서 중간 품질 지지가 확인되어 '
                      '충돌 비율 예외를 적용했습니다 (검증용 보정).')
    if clipped_gap_core:
        corrections['supported_clipped_terminal_gap'] = clipped_gap_core
        passed.append(f"저품질 말단 Gap을 포함한 {clipped_gap_core['excluded_columns']}개 정렬 열을 "
                      f"제외해도 중심 겹침 {clipped_gap_core['core_paired_bases']} bp와 양쪽 Q20 일치 "
                      f"{clipped_gap_core['core_q20_matches']} bp가 남습니다. 동일 염기 안의 Gap 이동을 "
                      "확인했고 중심에는 중간 품질의 단염기 Gap 한 개만 남아, "
                      "짧은 Gap 쌍 제한에 예외를 적용했습니다 (검증용 보정).")
    if equivalent_core:
        corrections['supported_equivalent_gap_core']=equivalent_core
        passed.append(f"끝부분 {equivalent_core['excluded_columns']}개 정렬 열의 불일치를 제외하면 "
                      f"양쪽 Q20 일치 {equivalent_core['core_q20_matches']} bp가 남습니다. "
                      '같은 염기 안에서 빈칸을 옮겨도 동일하게 맞는 배치를 확인했으며, '
                      '그 배치에서는 Q20 Gap 충돌이 한 개 이하라 제한적으로 연결을 허용했습니다 (검증용 보정).')
    if supported_pair:
        corrections["supported_short_gap_pair"] = supported_pair
        passed.append(f"반대 방향 단염기 Gap 두 개의 지지 Q가 {supported_pair['min_gap_support_q']}–"
                      f"{supported_pair['max_gap_support_q']}이고, 그 사이 양쪽 Q20 연속 일치가 "
                      f"{supported_pair['between_q20_run']} bp입니다. 보수적 정렬에서도 같은 Gap과 "
                      "연속 일치가 유지되어 연결을 허용했습니다 (검증용 보정).")
    if supported_core:
        corrections["supported_terminal_core"] = supported_core
        passed.append(f"불안정한 말단 {supported_core['extension_columns']}개 정렬 열을 제외한 중심은 "
                      f"겹침 {supported_core['core_paired_bases']} bp, 양쪽 Q20 일치 "
                      f"{supported_core['core_q20_matches']} bp, Q20 충돌 0개, "
                      f"저품질 Gap {supported_core['core_gaps']}개로 연결 근거가 유지됩니다 "
                      "(검증용 보정).")
    if corrections:
        passed[0] = "겹침·품질·연결 경계를 확인하고, 중심 일치 근거에 따른 제한적 보완 기준을 통과했습니다."
        result["applied_corrections"] = corrections
    return result


def _q20_alignment_path(coords, fseq, rseq, fq, rq):
    """한 배치의 Q20 일치, 염기 차이, Gap 지지를 기존 기준대로 계산한다."""
    matches = conflicts = mismatches = gap_regions = 0
    for (f, r), (next_f, next_r) in zip(coords, coords[1:]):
        if next_f > f and next_r > r:
            for a, b, qa, qb in zip(fseq[f:next_f], rseq[r:next_r], fq[f:next_f], rq[r:next_r]):
                if qa < 20 or qb < 20:
                    continue
                if a == b and a != 'N':
                    matches += 1
                else:
                    conflicts += 1
                    mismatches += a != 'N' and b != 'N'
        elif next_f > f:
            if 0 < r < len(rq) and min(rq[r-1], rq[r]) >= 20:
                supported = sum(q >= 20 for q in fq[f:next_f])
                conflicts += supported
                gap_regions += supported > 0
        elif 0 < f < len(fq) and min(fq[f-1], fq[f]) >= 20:
            supported = sum(q >= 20 for q in rq[r:next_r])
            conflicts += supported
            gap_regions += supported > 0
    return matches, conflicts, mismatches, gap_regions


def _optimal_paths(forward, reverse, selected, scores):
    """반대 방향에 동점이 없고 최고 점수 경로 수를 정확히 아는 경우만 반환한다."""
    fseq, raw_r = normalize_sequence(forward.sequence), normalize_sequence(reverse.sequence)
    complement_r = str(Seq(raw_r).reverse_complement())
    complemented = selected['reverse_orientation'] == 'Reverse complement'
    rseq, other = (complement_r, raw_r) if complemented else (raw_r, complement_r)
    fq, rq = forward.qualities, reverse.qualities[::-1] if complemented else reverse.qualities
    match, mismatch, gap_open, gap_extend = scores
    aligner = PairwiseAligner(mode='local', match_score=match, mismatch_score=mismatch,
                              open_gap_score=gap_open, extend_gap_score=gap_extend)
    aligner.wildcard = 'N'
    candidates = aligner.align(fseq, rseq)
    if candidates.score != selected['score'] or aligner.score(fseq, other) >= candidates.score:
        return None
    try:
        count = len(candidates)
    except OverflowError:
        return None
    return candidates, count, fseq, rseq, fq, rq


def _tied_q20_evidence(forward, reverse, selected, scores):
    """같은 방향과 양끝에서 최고 점수인 배치 전부를 비교한다."""
    paths = _optimal_paths(forward, reverse, selected, scores)
    if not paths:
        return None
    candidates, count, fseq, rseq, fq, rq = paths
    start = [selected['forward_start'], selected['reverse_start']]
    end = [selected['forward_end'], selected['reverse_end']]
    span = sum(end) - sum(start)
    if not 0 < count <= MAX_QT20_10_TIED_ALIGNMENTS or count * span > MAX_QT20_10_TIED_READ_POSITIONS:
        return None

    low, high, min_mismatches = 1.0, 0.0, span
    above_limit = above_with_repeated_gaps = 0
    for candidate in candidates:
        coords = candidate.coordinates.T.tolist()
        if coords[0] != start or coords[-1] != end:
            return None
        matches, conflicts, mismatches, gap_regions = _q20_alignment_path(coords, fseq, rseq, fq, rq)
        rate = conflicts / (matches + conflicts) if matches + conflicts else 0.0
        low, high = min(low, rate), max(high, rate)
        min_mismatches = min(min_mismatches, mismatches)
        above_limit += rate > MAX_Q20_CONFLICT_RATE
        above_with_repeated_gaps += rate > MAX_Q20_CONFLICT_RATE and gap_regions >= 2
    return dict(tied_alignments=count, above_limit=above_limit,
                above_limit_with_repeated_gaps=above_with_repeated_gaps,
                min_q20_base_mismatches=min_mismatches, conflict_rate_range=[low, high],
                selected_conflict_rate=selected['q20_conflict_rate'])


def confirm_qt20_window10_join(prediction, overlap, forward, reverse):
    """20/10의 긴 겹침에서 한 동점 배치만 선택해 생성이 예측되는 경우를 재검사한다.

    양끝·방향은 그대로인데 빈칸 배치가 달라진 경우에만 비교한다. 두 점수 모두
    동점 후보의 과반수가 기존 Q20 충돌 기준을 넘고, 보수적 비교의 과반수에
    복수 Gap 구간 및 모든 보수적 배치에 Q20 염기 불일치가 남는 경우만 제한한다.
    동점 후보는 독립 표본이 아니며, 이 검사는 조립 성공 확률을 계산하지 않는다.
    """
    if (not prediction['generated'] or prediction.get('decision_rule')
            or prediction.get('applied_corrections') or not overlap):
        return prediction
    core = overlap.get('core_alignment')
    geometry = ('forward_start', 'forward_end', 'reverse_start', 'reverse_end', 'reverse_orientation', 'connection')
    if (not core or overlap['connection'] not in ('F → R', 'R → F')
            or any(overlap[k] != core[k] for k in geometry)
            or min(overlap['paired_bases'], core['paired_bases']) <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['q20_conflict_rate'] > MAX_Q20_CONFLICT_RATE
            or overlap['q20_base_conflicts'] or not overlap['q20_gap_conflicts']
            or not core['q20_base_conflicts'] or not core['q20_gap_conflicts']):
        return prediction
    main_ties = _tied_q20_evidence(forward, reverse, overlap, PRIMARY_OVERLAP_SCORES)
    if not main_ties or main_ties['above_limit'] * 2 <= main_ties['tied_alignments']:
        return prediction
    core_ties = _tied_q20_evidence(forward, reverse, core, CONSERVATIVE_OVERLAP_SCORES)
    if (not core_ties or not core_ties['min_q20_base_mismatches']
            or core_ties['above_limit_with_repeated_gaps'] * 2 <= core_ties['tied_alignments']):
        return prediction
    evidence = {'main_ties': main_ties, 'core_ties': core_ties, 'limit': MAX_Q20_CONFLICT_RATE}
    return {
        'label': 'Contig2', 'state': 'separate', 'generated': False,
        'decision_rule': 'qt20_window10_tied_conflict',
        'rejection_evidence': {'qt20_window10_tied_conflict': evidence},
        'reasons': [
            f"20/10에서 같은 겹침의 최고 점수 배치를 전부 비교했을 때 Q20 충돌률이 {MAX_Q20_CONFLICT_RATE:.0%}를 넘는 배치가 "
            f"기본 {main_ties['above_limit']:,}/{main_ties['tied_alignments']:,}개, "
            f"보수적 {core_ties['above_limit']:,}/{core_ties['tied_alignments']:,}개입니다. "
            "보수적 배치 모두에 양쪽 Q20 이상 염기 불일치가 남고, 충돌 기준을 넘으면서 복수 Q20 Gap 구간이 있는 배치도 "
            "과반수여서 기본 정렬의 첫 배치만으로 연결을 허용하지 않습니다."
        ],
    }


def _same_single_gap_paths(forward, reverse, reference, scores, *, required_pair=None):
    """모든 최고 점수 경로의 양끝과 단염기 Gap의 방향·read 위치 범위를 확인한다.

    염기 쌍 구간과 단염기 Gap이 교대하는 정렬만 대상으로 한다. 정렬 문자열을
    경로마다 만들지 않고 각 Gap 양끝의 좌표를 검사한다. 허용 위치는 기존
    동점 검사에서 같은 염기만 통과해 얻은 범위다.
    required_pair는 방향을 맞춘 두 read에서 항상 서로 마주 봐야 하는 1부터 센 위치다.
    """
    paths = _optimal_paths(forward, reverse, reference, scores)
    if not paths:
        return None
    candidates, count, *_ = paths
    gaps = reference['equivalent_gap_support']
    segments = 2 * len(gaps) + 1
    if not count or count * segments > MAX_TIED_GAP_PATH_SEGMENTS:
        return None
    start = [reference['forward_start'], reference['reverse_start']]
    end = [reference['forward_end'], reference['reverse_end']]
    expected = []
    for gap in gaps:
        kind, positions = _equivalent_gap_source_key(reference, gap)
        # F Gap이면 R의 좌표만, R Gap이면 F의 좌표만 1 증가한다.
        axis = 1 if kind == 'F Gap' else 0
        expected.append((axis, set(positions)))
    for path in candidates:
        coords = path.coordinates.T.tolist()
        if len(coords) != segments + 1 or coords[0] != start or coords[-1] != end:
            return None
        if required_pair is not None:
            f, r = required_pair
            # 각 대각선 구간 (a, b]에서 두 좌표가 같은 거리만큼 진행했는지 확인한다.
            if not any(0 < f - a[0] == r - a[1] <= b[0] - a[0]
                       for a, b in zip(coords[::2], coords[1::2])):
                return None
        for j, (axis, positions) in enumerate(expected):
            a, b = coords[2*j+1], coords[2*j+2]
            if (b[axis] != a[axis] + 1 or b[1-axis] != a[1-axis]
                    or b[axis] not in positions):
                return None
    return count


def confirm_asymmetric_gap_join(label, prediction, overlap, forward, reverse):
    """20/10·30의 긴 겹침에서 한 방향에 몰려 기존 양방향 검사를 통과한 Gap을 확인한다."""
    min_sites = QT30_RECURRENT_Q20_SITES if label == '30' else MIN_RECURRING_Q20_SITES
    if (label not in ('20/10', '30') or not prediction['generated']
            or prediction.get('decision_rule') or prediction.get('applied_corrections')
            or not overlap or overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['connection'] not in ('F → R', 'R → F') or overlap['junction_unaligned']
            or overlap['ambiguous'] or overlap['mismatches'] or overlap['longest_gap'] != 1
            or overlap['q20_gap_conflicts'] < min_sites + 1
            or (overlap['q20_matches'] + overlap['q20_conflicts'])
                < LONG_OVERLAP_MAX_Q20_FRACTION * len(overlap['markers'])):
        return prediction
    core = overlap.get('core_alignment')
    if not core or not _same_alignment_span(overlap, core):
        return prediction
    gaps = overlap['equivalent_gap_support']
    if len(gaps) != overlap['gaps']:
        return prediction
    regions = [{
        'kind': g['kind'], 'first_column': g['placements'][0]['column'],
        'last_column': g['placements'][-1]['column'], 'min_support_q': g['min_support_q'],
        'max_support_q': g['max_support_q'],
    } for g in gaps]
    # 두 Gap이 인접하거나 서로 이동 범위를 침범하면 독립된 구간으로 세지 않는다.
    if any(a['last_column'] + 1 >= b['first_column'] for a, b in zip(regions, regions[1:])):
        return prediction
    stable = [g for g in regions if g['min_support_q'] >= 20]
    counts = {role: sum(g['kind'] == role + ' Gap' for g in stable) for role in ('F', 'R')}
    if min(counts.values()) != 1 or max(counts.values()) < min_sites:
        return prediction
    strong = [g for g in stable if g['min_support_q'] >= CORE_CONFLICT_QUALITY_LIMIT]
    # 기존 5:1 이상은 서로 반대인 Q30 두 곳을 비교한다. 30 단독의 4:1에서는
    # 다섯 Gap 모두 Q20이어야 하고, Q30이 한쪽 3곳 이상·반대쪽 1곳이어야 한다.
    # 이때는 반복되는 쪽의 Q30 두 곳이 이동 범위까지 같은 100열 안에 있어야 한다.
    concentrated = label == '30' and max(counts.values()) == QT30_RECURRENT_Q20_SITES
    if concentrated:
        strong_counts = {role: sum(g['kind'] == role + ' Gap' for g in strong) for role in counts}
        if (len(stable) != len(regions) or min(strong_counts.values()) != 1
                or max(strong_counts.values()) < QT30_MIN_RECURRENT_Q30_SITES):
            return prediction
    pair = next(((a, b) for i, a in enumerate(strong) for b in strong[i+1:]
                 if (a['kind'] == b['kind']) == concentrated
                 and b['last_column'] - a['first_column'] < CONFLICT_CLUSTER_COLUMNS), None)
    if not pair:
        return prediction
    checked = {}
    for name, ref, scores in (('main', overlap, PRIMARY_OVERLAP_SCORES),
                              ('conservative', core, CONSERVATIVE_OVERLAP_SCORES)):
        count = _same_single_gap_paths(forward, reverse, ref, scores)
        if not count:
            return prediction
        checked[name] = count
    evidence = {'gap_counts': counts, 'gap_regions': stable, 'checked': checked,
                'strong_pair_columns': [pair[0]['first_column'], pair[1]['last_column']],
                'main_conflict_rate': overlap['q20_conflict_rate']}
    if concentrated:
        rule = 'qt30_concentrated_gaps'
        evidence['q30_counts'] = strong_counts
        return {
            'label': 'Contig2', 'state': 'separate', 'generated': False,
            'decision_rule': rule, 'rejection_evidence': {rule: evidence},
            'reasons': [
                f"30의 전체 Q20 충돌률은 {overlap['q20_conflict_rate']:.2%}입니다. "
                f"기본 {checked['main']:,}개와 보수적 {checked['conservative']:,}개의 최고 점수 배치에서 "
                f"단염기 Gap이 Q20 이상으로 F {counts['F']}곳, R {counts['R']}곳에 남습니다. "
                f"최저 지지 품질이 Q{CORE_CONFLICT_QUALITY_LIMIT} 이상인 곳은 "
                f"F {strong_counts['F']}곳, R {strong_counts['R']}곳입니다. "
                f"그중 같은 방향 두 곳이 정렬 {pair[0]['first_column']}–{pair[1]['last_column']}열에 "
                "모여 있어 Contig2로 예상합니다."
            ],
        }
    rule = 'asymmetric_q20_gap_pair'
    return {
        'label': 'Contig2', 'state': 'separate', 'generated': False,
        'decision_rule': rule, 'rejection_evidence': {rule: evidence},
        'reasons': [
            f"{label}의 전체 Q20 충돌률은 {overlap['q20_conflict_rate']:.2%}입니다. "
            f"기본 {checked['main']:,}개와 보수적 {checked['conservative']:,}개의 최고 점수 배치에서 "
            f"Q20 이상으로 남는 단염기 Gap은 F {counts['F']}곳, R {counts['R']}곳입니다. "
            f"그중 서로 반대 방향인 두 곳은 같은 {CONFLICT_CLUSTER_COLUMNS}열 안에서 "
            f"최저 지지 품질도 Q{CORE_CONFLICT_QUALITY_LIMIT} 이상이어서 Contig2로 예상합니다."
        ],
    }


def _qt30_window10_terminal_tie(overlap, correction, forward, reverse):
    """말단을 빼는 예외와 같은 점수로 Q20 일치를 모두 보존할 수 있는지 확인한다.

    같은 위치의 두 Gap이 반복 염기 안에서 움직여도 Q20으로 지지되고, 짧은
    정렬에서 빠진 염기 쌍이 모두 양쪽 Q20 일치인 경우만 비교한다. 최고 점수
    후보에 다른 배치가 섞이거나 전체를 확인할 수 없으면 예외를 유지한다.
    """
    clipped = correction['core_alignment']
    lost = overlap['paired_bases'] - clipped['paired_bases']
    if (lost <= 0 or lost != overlap['q20_matches'] - clipped['q20_matches']
            or lost != clipped['junction_unaligned'] or lost != clipped['junction_q20']
            or overlap['q20_conflict_rate'] <= MAX_Q20_CONFLICT_RATE):
        return None

    def profile(item):
        gaps = item['equivalent_gap_support']
        if (item['mismatches'] or item['ambiguous'] or item['longest_gap'] != 1
                or len(gaps) != item['gaps'] or any(g['min_support_q'] < 20 for g in gaps)):
            return None
        # 반복 염기에서 Gap 열 번호가 달라도 실제 read 위치 집합은 같다.
        span = tuple(item[k] for k in ('connection', 'reverse_orientation', 'forward_start',
                     'forward_end', 'reverse_start', 'reverse_end', 'q20_matches', 'junction_q20'))
        return span, {_equivalent_gap_source_key(item, g) for g in gaps}

    full_key, short_key = profile(overlap), profile(clipped)
    if (not full_key or not short_key or {k[0] for k in full_key[1]} != {'F Gap', 'R Gap'}
            or not short_key[1] < full_key[1]):
        return None
    counts = {'main': 0, 'full': 0, 'clipped': 0}
    for scores, reference, primary in ((PRIMARY_OVERLAP_SCORES, overlap, True),
                                       (CONSERVATIVE_OVERLAP_SCORES, clipped, False)):
        candidates = _align_overlap(forward, reverse, scores,
                                    alignment_limit=MAX_TIED_CORE_ALIGNMENTS + 1, return_all=True)
        best = [c for c in candidates if c['score'] == reference['score']]
        if not best or len(best) > MAX_TIED_CORE_ALIGNMENTS:
            return None
        for item in best:
            key = profile(item)
            if key == full_key:
                counts['main' if primary else 'full'] += 1
            elif not primary and key == short_key:
                counts['clipped'] += 1
            else:
                return None
    if not all(counts.values()):
        return None

    def metrics(item):
        return {k: item[k] for k in ('paired_bases', 'q20_matches', 'q20_gap_conflicts',
                                      'q20_conflict_rate', 'junction_q20')}

    return {'checked': counts, 'conservative_score': clipped['score'],
            'full': metrics(overlap), 'clipped': metrics(clipped), 'q20_matches_lost': lost,
            'gap_min_q': {g['kind']: g['min_support_q'] for g in overlap['equivalent_gap_support']},
            'limit': MAX_Q20_CONFLICT_RATE}


def confirm_qt30_window10_join(prediction, overlap, forward, reverse):
    """30/10의 짧은 겹침에서는 말단 제외 동점을, 긴 겹침에서는 반복 Gap을 확인한다.

    긴 겹침은 기존 양방향 반복 검사와 같이 최소 네 곳의 Q20 Gap을 요구한다.
    한쪽 세 곳 이상 / 반대쪽 한 곳인 경우에 한해, 반복되는 쪽에서 최저 지지
    Q가 30 이상인 Gap 두 곳 이상이 기본·보수적 정렬의 모든 최고 점수 배치에
    남아야 한다. 반복 염기 안에서 Gap이 움직인 경우 같은 위치 범위끼리 비교한다.
    """
    if not prediction['generated'] or prediction.get('decision_rule') or not overlap:
        return prediction
    corrections = prediction.get('applied_corrections', {})
    if corrections:
        if set(corrections) != {'supported_terminal_q20_gap_core'}:
            return prediction
        tie = _qt30_window10_terminal_tie(
            overlap, corrections['supported_terminal_q20_gap_core'], forward, reverse)
        if not tie:
            return prediction
        rule = 'qt30_window10_terminal_tie'
        return {
            'label': 'Contig2', 'state': 'separate', 'generated': False,
            'decision_rule': rule, 'rejection_evidence': {rule: tie},
            'reasons': [
                f"30/10에서 말단을 유지해도 보수적 정렬 점수는 같고, 양쪽 Q20 일치가 "
                f"{tie['clipped']['q20_matches']}개에서 {tie['full']['q20_matches']}개로 늘어납니다. "
                f"두 Gap의 최저 지지 품질은 F Gap Q{tie['gap_min_q']['F Gap']}, "
                f"R Gap Q{tie['gap_min_q']['R Gap']}입니다. 말단 제외 예외를 적용하지 않으면 "
                f"Q20 충돌률이 {tie['full']['q20_conflict_rate']:.2%}로 기준 {tie['limit']:.0%}를 넘습니다."
            ],
        }
    core = overlap.get('core_alignment')
    if not core or overlap['connection'] not in ('F → R', 'R → F'):
        return prediction
    geometry_keys = ('forward_start', 'forward_end', 'reverse_start', 'reverse_end',
                     'reverse_orientation', 'connection')
    geometry = tuple(overlap[k] for k in geometry_keys)

    def profile(item):
        if (tuple(item[k] for k in geometry_keys) != geometry
                or item['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
                or item['longest_gap'] != 1 or item['mismatches'] or item['ambiguous']
                or item['junction_unaligned']
                or (item['q20_matches'] + item['q20_conflicts'])
                    < LONG_OVERLAP_MAX_Q20_FRACTION * len(item['markers'])):
            return {}
        return {_equivalent_gap_source_key(item, gap): (gap['min_support_q'], gap['max_support_q'])
                for gap in item['equivalent_gap_support'] if gap['min_support_q'] >= 20}

    def common(left, right):
        return {key: (min(lo, right[key][0]), max(hi, right[key][1]))
                for key, (lo, hi) in left.items() if key in right}

    def pattern(gaps):
        counts = {role: sum(k[0] == role + ' Gap' for k in gaps) for role in ('F', 'R')}
        if min(counts.values()) != 1 or max(counts.values()) < 3:
            return None
        recurring = max(counts, key=counts.get)
        strong = sum(k[0] == recurring + ' Gap' and lo >= CORE_CONFLICT_QUALITY_LIMIT
                     for k, (lo, _) in gaps.items())
        return (counts, strong) if strong >= MIN_BIDIRECTIONAL_GAP_REGIONS else None

    supported = common(profile(overlap), profile(core))
    if pattern(supported) is None:
        return prediction
    checked = {}
    for name, scores, ref in (('main', PRIMARY_OVERLAP_SCORES, overlap),
                              ('conservative', CONSERVATIVE_OVERLAP_SCORES, core)):
        candidates = _align_overlap(forward, reverse, scores,
                                    alignment_limit=MAX_EQUIVALENT_GAP_PLACEMENTS + 1, return_all=True)
        best = [item for item in candidates if item['score'] == ref['score']]
        if not best or len(best) > MAX_EQUIVALENT_GAP_PLACEMENTS:
            return prediction
        for item in best:
            supported = common(supported, profile(item))
            if pattern(supported) is None:
                return prediction
        checked[name] = len(best)
    counts, strong = pattern(supported)
    evidence = {'gap_counts': counts, 'recurring_q30_regions': strong, 'checked': checked,
                'main_conflict_rate': overlap['q20_conflict_rate'], 'gap_regions': []}
    for gap in overlap['equivalent_gap_support']:
        key = _equivalent_gap_source_key(overlap, gap)
        if key in supported:
            lo, hi = supported[key]
            evidence['gap_regions'].append({'kind': gap['kind'], 'column': gap['column'],
                                            'oriented_read_positions': list(key[1]),
                                            'min_support_q': lo, 'max_support_q': hi})
    return {
        'label': 'Contig2', 'state': 'separate', 'generated': False,
        'decision_rule': 'qt30_window10_repeated_gap',
        'rejection_evidence': {'qt30_window10_repeated_gap': evidence},
        'reasons': [
            f"30/10에서 같은 겹침의 최고 점수 배치(기본 {checked['main']:,}개, "
            f"보수적 {checked['conservative']:,}개)를 모두 확인해도 양쪽 Q20이 지지하는 "
            f"단염기 Gap이 F {counts['F']}곳, R {counts['R']}곳에 남았습니다. "
            f"Gap이 반복된 쪽에서 {strong}곳은 동점 위치의 최저 지지 Q도 "
            f"{CORE_CONFLICT_QUALITY_LIMIT} 이상입니다. 전체 충돌률이 낮아도 결합을 보류합니다."
        ],
    }


def confirm_qt30_window20_join(prediction, overlap, forward, reverse):
    """30/20에서 같은 방향의 고품질 Gap 사이에 남은 염기 차이를 확인한다.

    반대 방향에도 고품질 Gap이 있고 기본·보수적 정렬의 모든 최고 점수
    경로에서 동일한 Gap 구간과 염기 쌍이 유지될 때만 적용한다. 긴 겹침의
    일반 생성 판정만 재검토하며, 절단 범위와 공통 충돌률 기준은 바꾸지 않는다.
    """
    if (not prediction['generated'] or prediction.get('decision_rule')
            or prediction.get('applied_corrections') or not overlap
            or overlap['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or overlap['connection'] not in ('F → R', 'R → F') or overlap['junction_unaligned']
            or overlap['mismatches'] != 1 or overlap['q20_base_conflicts'] != 1
            or overlap['ambiguous'] or overlap['longest_gap'] != 1
            or (overlap['q20_matches'] + overlap['q20_conflicts'])
                < LONG_OVERLAP_MAX_Q20_FRACTION * len(overlap['markers'])):
        return prediction
    core = overlap.get('core_alignment')
    if not core or not _same_alignment_span(overlap, core):
        return prediction
    gaps = overlap['equivalent_gap_support']
    if (len(gaps) != overlap['gaps'] or len(gaps) < 3
            or {g['kind'] for g in gaps} != {'F Gap', 'R Gap'}
            or any(g['min_support_q'] < CORE_CONFLICT_QUALITY_LIMIT for g in gaps)):
        return prediction
    mismatch = next(e for e in overlap['events'] if e['kind'] == '염기 불일치')
    regions = [{'kind': g['kind'], 'first_column': g['placements'][0]['column'],
                'last_column': g['placements'][-1]['column'], 'min_support_q': g['min_support_q'],
                'max_support_q': g['max_support_q']} for g in gaps]
    if any(a['last_column'] + 1 >= b['first_column'] for a, b in zip(regions, regions[1:])):
        return prediction
    # Gap의 가능한 모든 위치에서 같은 방향 두 구간이 불일치 양쪽에 남아야 한다.
    left = {g['kind'] for g in regions if g['last_column'] < mismatch['column']}
    right = {g['kind'] for g in regions if g['first_column'] > mismatch['column']}
    if not left.intersection(right):
        return prediction
    pair = (mismatch['f_position'], mismatch['r_position'])
    checked = {}
    for name, ref, scores in (('main', overlap, PRIMARY_OVERLAP_SCORES),
                              ('conservative', core, CONSERVATIVE_OVERLAP_SCORES)):
        count = _same_single_gap_paths(forward, reverse, ref, scores, required_pair=pair)
        if not count:
            return prediction
        checked[name] = count
    evidence = {'gap_regions': regions, 'base_mismatch': mismatch, 'checked': checked,
                'main_conflict_rate': overlap['q20_conflict_rate']}
    rule = 'qt30_window20_gap_mismatch'
    return {
        'label': 'Contig2', 'state': 'separate', 'generated': False,
        'decision_rule': rule, 'rejection_evidence': {rule: evidence},
        'reasons': [
            f"30/20의 전체 Q20 충돌률은 {overlap['q20_conflict_rate']:.2%}입니다. "
            f"기본 {checked['main']:,}개와 보수적 {checked['conservative']:,}개의 최고 점수 배치에서 "
            f"양방향에 걸쳐 최저 지지 품질 Q{CORE_CONFLICT_QUALITY_LIMIT} 이상인 단염기 Gap "
            f"{len(gaps)}곳이 유지됩니다. 같은 방향의 두 Gap 사이에 Q{mismatch['support_q']} "
            "염기 불일치도 같은 위치에 남아 Contig2로 예상합니다."
        ],
    }


def _qt30_gap_sites(row):
    """반복 염기 안의 동점 위치를 한 구간으로 모으고 원본 두 read의 좌표로 옮긴다."""
    o, pred = row['overlap'], row['prediction']
    if ((not pred['generated'] and pred.get('state') != 'separate')
            or pred.get('decision_rule') or pred.get('applied_corrections')
            or not o or o['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or o['connection'] not in ('F → R', 'R → F') or o['junction_unaligned']
            or o['ambiguous'] or o['mismatches'] or o['longest_gap'] != 1
            or o['q20_gap_conflicts'] < MIN_SHARED_QT30_GAPS
            or o['q20_matches'] + o['q20_conflicts'] < LONG_OVERLAP_MAX_Q20_FRACTION * len(o['markers'])):
        return {}
    core = o.get('core_alignment')
    if (not core or core['paired_bases'] <= MAX_SHORT_GAP_PAIR_BASES
            or any(o[k] != core[k] for k in ('reverse_orientation', 'connection'))):
        return {}
    gaps = o['equivalent_gap_support']
    if len(gaps) != o['gaps']:
        return {}
    f, r = row['trim_metadata']
    rc = o['reverse_orientation'] == 'Reverse complement'
    # 정렬 직전까지 소비한 염기 수(0부터). Gap마다 해당 방향의 소비량만 하나 줄어든다.
    offset = [o['forward_start'], o['reverse_start']]
    raw_start = (f['start_1based'] - 1, r['original_bases'] - r['end_1based'] if rc else r['start_1based'] - 1)
    sites = {}
    previous_end = 0
    for g in gaps:
        first, last = g['placements'][0]['column'], g['placements'][-1]['column']
        if previous_end and first <= previous_end + 1:
            return {}
        previous_end = last
        gap_axis = 0 if g['kind'] == 'F Gap' else 1
        if g['min_support_q'] >= 20:
            start = tuple(x + first - 1 for x in offset)
            width = last - first + 1
            # 두 read의 경계와 이동 폭이 모두 같아야 같은 Gap으로 인정한다.
            f_pos, r_pos = raw_start[0] + start[0], raw_start[1] + start[1]
            key = (g['kind'], f_pos, r_pos, width)
            pos = r_pos if gap_axis == 0 else f_pos
            if gap_axis == 0 and rc:
                pos = r['original_bases'] - pos - width
            sites[key] = {'start': start, 'region': {
                'kind': g['kind'], 'first_column': first, 'last_column': last,
                'min_support_q': g['min_support_q'], 'max_support_q': g['max_support_q'],
                'source_read': 'R' if gap_axis == 0 else 'F', 'source_range': [pos + 1, pos + width],
            }}
        offset[gap_axis] -= 1
    return sites


def _qt30_supported_group(common, profiles):
    """같은 방향에 Q20 세 곳 이상, 그중 두 곳 이상은 두 검사창 모두에서 Q30 이상."""
    for kind in ('F Gap', 'R Gap'):
        group = [key for key in common if key[0] == kind]
        if len(group) < MIN_SHARED_QT30_GAPS:
            continue
        strong = sum(min(p[key]['region']['min_support_q'] for p in profiles)
                     >= CORE_CONFLICT_QUALITY_LIMIT for key in group)
        if strong >= MIN_SHARED_QT30_STRONG_GAPS:
            return group, strong
    return None


def _qt30_shared_paths(row, pair, profile, common):
    """양끝이나 그 밖의 Gap이 달라도 모든 최고 점수 경로에 남는 위치만 보존한다."""
    o = row['overlap']
    # 한 칸 움직이는 선분만 인정한다. 동점 범위를 이탈하거나 다른 read 경계로
    # 옮겨 간 Gap은 방향이 같아도 제외한다. 후보 일부만 확인해서 판정을 바꾸지 않는다.
    allowed = {}
    for key in common:
        f, r = profile[key]['start']
        df, dr = (0, 1) if key[0] == 'F Gap' else (1, 0)
        for shift in range(key[3]):
            allowed[f + shift, r + shift, df, dr] = key
    checked = {}
    for name, ref, scores in (('main', o, PRIMARY_OVERLAP_SCORES),
                              ('conservative', o['core_alignment'], CONSERVATIVE_OVERLAP_SCORES)):
        paths = _optimal_paths(*pair, ref, scores)
        if not paths or not 0 < paths[1] <= MAX_EQUIVALENT_GAP_PLACEMENTS:
            return None
        candidates, count, *_ = paths
        checked[name] = count
        for path in candidates:
            coords = path.coordinates.T.tolist()
            observed = {allowed.get((a, b, c - a, d - b))
                        for (a, b), (c, d) in zip(coords, coords[1:])}
            common.intersection_update(observed)
            if len(common) < MIN_SHARED_QT30_GAPS:
                return None
    return checked


def confirm_shared_qt30_joins(rows, trimmed_pairs):
    """정렬 근거는 두 창에서 확인하고, 보정이 없는 일반 생성 판정만 변경한다."""
    selected = [r for r in rows if r['condition']['label'] in ('30/10', '30/20')]
    if len(selected) != 2 or not any(r['prediction']['generated'] for r in selected):
        return
    profiles = [_qt30_gap_sites(row) for row in selected]
    common = profiles[0].keys() & profiles[1].keys()
    if not _qt30_supported_group(common, profiles):
        return
    a, b = (row['overlap'] for row in selected)
    if any(a[k] != b[k] for k in ('reverse_orientation', 'connection')):
        return
    checked = {}
    for row, profile in zip(selected, profiles):
        label = row['condition']['label']
        checked[label] = _qt30_shared_paths(row, trimmed_pairs[label], profile, common)
        if not checked[label]:
            return
    supported = _qt30_supported_group(common, profiles)
    if not supported:
        return
    group, strong = supported
    rule = 'qt30_shared_directional_gaps'
    for row, profile in zip(selected, profiles):
        # 다른 창이 먼저 분리로 판정됐어도 그 창의 정렬은 비교하되, 기존 사유를 보존한다.
        if not row['prediction']['generated']:
            continue
        label = row['condition']['label']
        regions = [profile[k]['region'] for k in profile if k in group]
        rate = row['overlap']['q20_conflict_rate']
        evidence = {'gap_regions': regions, 'shared_q30_count': strong, 'checked': checked,
                    'main_conflict_rate': rate}
        row['prediction'] = {
            'label': 'Contig2', 'state': 'separate', 'generated': False,
            'decision_rule': rule, 'rejection_evidence': {rule: evidence},
            'reasons': [
                f"{label}의 Q20 충돌률은 {rate:.2%}입니다. 30/10과 30/20의 기본·보수적 정렬에서 "
                f"최고 점수 배치를 모두 비교해도 같은 원본 위치에 {regions[0]['kind']} "
                f"{len(regions)}곳이 남습니다. 최저 지지 품질은 모두 Q20 이상이고 그중 "
                f"{strong}곳은 Q{CORE_CONFLICT_QUALITY_LIMIT} 이상이어서 Contig2로 예상합니다."
            ],
        }


def assembly_support_summary(rows):
    """생성 예상 정렬에서 길이·두 read 지지를 계산한다. 실제 조립 Q를 추정하지 않는다.

    두 read의 바깥쪽 끝은 유지하고 연결 안쪽의 미정렬 구간은 제외한 모델 길이다.
    추가 절단·확장·Gap 재배치에 따라 실제 Contig와 다를 수 있다. 품질/동정 통과나
    재반응 성공 여부를 이 길이로 정하지 않는다. 서로 다른 조건 간 길이는 상대값으로만 표시한다.
    """
    for row in rows:
        o = row['overlap']
        span = None
        if (row['prediction']['generated'] and o
                and o['connection'] in ('F → R','R → F')):
            span = max(0, sum(row['lengths']) - o['paired_bases'] - o['junction_unaligned'])
        row['assembly_support'] = {
            'source': 'AB1 model estimate', 'estimated_span_bp': span,
            'paired_bases': o['paired_bases'] if span else None,
            'both_q20_matches': o['q20_matches'] if span else None,
            'two_read_fraction': o['paired_bases'] / span if span else None,
        }
    longest = max((r['assembly_support']['estimated_span_bp'] or 0 for r in rows), default=0)
    for row in rows:
        support = row['assembly_support']; span = support['estimated_span_bp']
        support.update(longest_generated_span_bp=longest or None,
                       relative_length=span / longest if span and longest else None,
                       length_deficit_bp=longest - span if span else None)


def analyze_reads(reads):
    if len(reads) != 2:
        raise ValueError("F/R 두 개의 AB1 파일이 필요합니다.")
    rows = []
    trimmed_pairs = {}
    for condition in CONDITIONS:
        processed = [trim_read(read, condition) for read in reads]
        forward, reverse = (item[0] for item in processed)
        if condition.label in ('30/10', '30/20'):
            trimmed_pairs[condition.label] = (forward, reverse)
        lengths = [len(forward.sequence), len(reverse.sequence)]
        quality_bases = [usable_quality_bases(forward), usable_quality_bases(reverse)]
        overlap = inspect_overlap(forward, reverse)
        prediction = predict_contig(lengths, overlap, quality_bases)
        if condition.label == '20/10':
            prediction = confirm_qt20_window10_join(prediction, overlap, forward, reverse)
        elif condition.label == '30/10':
            prediction = confirm_qt30_window10_join(prediction, overlap, forward, reverse)
        elif condition.label == '30/20':
            prediction = confirm_qt30_window20_join(prediction, overlap, forward, reverse)
        if condition.label in ('20/10', '30'):
            prediction = confirm_asymmetric_gap_join(condition.label, prediction, overlap, forward, reverse)
        rows.append({
            "condition": asdict(condition), "lengths": lengths, "quality_bases": quality_bases,
            "trim_metadata": [item[1] for item in processed], "overlap": overlap, "prediction": prediction,
        })
    confirm_shared_qt30_joins(rows, trimmed_pairs)
    assembly_support_summary(rows)
    return rows


def summary_rows(rows):
    records = []
    for row in rows:
        overlap = row["overlap"] or {}
        prediction = row["prediction"]
        evidence = long_overlap_evidence(row["overlap"])
        extension = unsupported_terminal_extension(row["overlap"])
        terminal = persistent_weak_terminal_gap(row["overlap"])
        compensation = compensating_gap_conflicts(row['overlap'])
        records.append({
            "조건": row["condition"]["label"], "예측 결과": prediction["label"],
            "Contig 생성 예측": "생성" if prediction["generated"] else "생성 안 됨",
            "F 길이 (bp)": row["lengths"][0], "R 길이 (bp)": row["lengths"][1],
            "F Q20 유효 염기 (bp)": row["quality_bases"][0],
            "R Q20 유효 염기 (bp)": row["quality_bases"][1],
            "모델 연결 길이 추정 (bp)": row.get('assembly_support', {}).get('estimated_span_bp'),
            "모델 두 read 지지 비중 (%)": (round(100 * row['assembly_support']['two_read_fraction'], 2)
                if row.get('assembly_support', {}).get('two_read_fraction') is not None else None),
            "생성 예상 최장 길이 대비 (%)": (round(100 * row['assembly_support']['relative_length'], 2)
                if row.get('assembly_support', {}).get('relative_length') is not None else None),
            "겹침 (bp)": overlap.get("paired_bases", 0),
            "Gap 포함 일치율 (%)": round(overlap.get("gap_identity", 0), 2),
            "Q20 지지 일치율 (%)": round(overlap.get("quality_identity", 0), 2),
            "Q20 염기 충돌": overlap.get("q20_base_conflicts", 0),
            "Q20 Gap 충돌": overlap.get("q20_gap_conflicts", 0),
            "Q30 충돌": evidence["q30_conflicts"],
            "최장 연속 Q30 Gap": evidence.get('q30_gap_run', 0),
            "양쪽 Q20 지지 비중 (%)": (round(100 * evidence["q20_supported_fraction"], 2)
                                    if evidence["q20_supported_fraction"] is not None else None),
            "긴 저품질 겹침 보정 적용": prediction.get("decision_rule") == "long_low_quality",
            "중심 Q20 지지 Gap 쌍 보정 적용": "supported_short_gap_pair" in prediction.get("applied_corrections", {}),
            "단순 중심 정렬 말단 보정 적용": "supported_terminal_core" in prediction.get("applied_corrections", {}),
            "동점 Gap 배치와 말단 보정 적용": "supported_equivalent_gap_core" in prediction.get("applied_corrections", {}),
            "저품질 말단 Gap 제외 보정 적용": "supported_clipped_terminal_gap" in prediction.get("applied_corrections", {}),
            "Q20 Gap 쌍 말단 제외 보정 적용": "supported_terminal_q20_gap_core" in prediction.get("applied_corrections", {}),
            "동점 중심 정렬 보완 적용": prediction.get('applied_corrections', {}).get('supported_terminal_q20_gap_core', {}).get('used_tied_core', False),
            "양쪽 바깥 지지 Gap 쌍 보완 적용": 'supported_flanked_mixed_gap_pair' in prediction.get('applied_corrections', {}),
            "짧은 겹침 말단 반복 Gap 검사": persistent_short_terminal_gap_chain(row['overlap']) is not None,
            "말단 동점 Gap 중심 보정 적용": 'supported_ambiguous_terminal_gap' in prediction.get('applied_corrections', {}),
            "양끝 동점 Gap 단일 중심 보정 적용": 'supported_two_ends_single_core' in prediction.get('applied_corrections', {}),
            "양끝 제외 후 내부 Gap 쌍 검사": unresolved_two_gap_core(row['overlap']) is not None,
            "말단 제외 후 반대편 Q20 지지 부족 검사": vulnerable_terminal_gap_correction(row['overlap']) is not None,
            "동점 배치에 유지되는 짧은 혼합 Gap 쌍 검사": stable_mixed_short_pair(row['overlap']) is not None,
            "양끝 Gap 동점 품질 모호성 검사": bool(overlap.get('unstable_terminal_gap_pair')),
            "양끝 확장의 Q20 지지 부족 검사": bool(overlap.get('weak_two_end_extension')),
            "동점 배치의 반복 혼합 품질 Gap 세 곳 검사": bool(overlap.get('persistent_variable_gap_cluster')),
            "짧은 겹침 양끝의 분산 Gap 세 곳 검사": bool((overlap.get('persistent_variable_gap_cluster') or {}).get('distributed_terminal_chain')),
            "동점 배치의 중간 품질 Gap 쌍 보정 적용": 'supported_variable_gap_pair' in prediction.get('applied_corrections', {}),
            "반대 Gap 배치의 Q30 염기 차이 검사": compensation is not None,
            "대체 배치의 Q30 염기 차이 개수": compensation['q30_mismatch_count'] if compensation else 0,
            "긴 겹침 양방향 반복 Gap 검사": persistent_moderate_bidirectional_gaps(row['overlap']) is not None,
            "긴 겹침 고품질 Gap·연속 염기 차이 검사": persistent_strong_gap_and_adjacent_mismatches(row['overlap']) is not None,
            "같은 방향 반복 말단 Gap 검사": persistent_same_direction_gaps(row['overlap']) is not None,
            "짧은 겹침 반복 Gap·염기 차이 검사": persistent_short_gap_mismatch(row['overlap']) is not None,
            "반복 Gap·염기 차이 상세": json.dumps(prediction.get('rejection_evidence', {}), ensure_ascii=False),
            "정렬 확인 경고": (prediction.get('alignment_review') or {}).get('message',''),
            "F Q20 Gap 구간": overlap.get("q20_gap_regions", {}).get("F", 0),
            "R Q20 Gap 구간": overlap.get("q20_gap_regions", {}).get("R", 0),
            "첫 Gap 앞 연속 Q20 일치 (bp)": overlap.get("gap_outer_q20_anchors", {}).get("left", 0),
            "마지막 Gap 뒤 연속 Q20 일치 (bp)": overlap.get("gap_outer_q20_anchors", {}).get("right", 0),
            "반대 방향 Gap 쌍 사이 최장 연속 Q20 일치 (bp)": (overlap.get("opposing_gap_pair") or {}).get("between_q20_run"),
            "반대 방향 Gap 쌍 중 Q20 이상 개수": (overlap.get("opposing_gap_pair") or {}).get("q20_gap_count"),
            "연결 경계 잔여 (bp)": overlap.get("junction_unaligned", 0),
            "연결 경계 Q20 잔여 (bp)": overlap.get("junction_q20", 0),
            "말단 보수적 비교 겹침 (bp)": (overlap.get("core_alignment") or {}).get("paired_bases", 0),
            "말단 보수적 비교 Gap (bp)": (overlap.get("core_alignment") or {}).get("gaps", 0),
            "품질 지지 없는 말단 확장 검사": extension is not None,
            "품질 지지 없는 확장 정렬 열": extension["extension_columns"] if extension else 0,
            "해당 확장의 추가 Q20 일치 (bp)": extension["additional_q20_matches"] if extension else None,
            "보수적 정렬의 약한 말단 Gap 검사": terminal is not None,
            "해당 말단 Gap 지지 Q": terminal["low_gap_support_q"] if terminal else None,
            "해당 Gap 바깥 연속 Q20 일치 (bp)": terminal["outer_q20_run"] if terminal else None,
            "국소 Q20 충돌 최대 개수": overlap.get("conflict_cluster", {}).get("count", 0),
            "국소 충돌 구간 시작 (정렬 위치)": overlap.get("conflict_cluster", {}).get("start_column"),
            "국소 충돌 구간 끝 (정렬 위치)": overlap.get("conflict_cluster", {}).get("end_column"),
            "판정 근거": " / ".join(prediction["reasons"]), "분석 버전": APP_VERSION,
        })
    return records


def alignment_preview(overlap, width=90):
    lines = []
    for start in range(0, len(overlap["markers"]), width):
        end = start + width
        lines.extend(["F  " + overlap["aligned_f"][start:end],
                      "   " + overlap["markers"][start:end],
                      "R  " + overlap["aligned_r"][start:end], ""])
    return "\n".join(lines)


def quality_summary(reads):
    return pd.DataFrame([{
        "Read": r.name, "파일": r.file_name, "길이": len(r.sequence),
        "평균 Q": round(sum(r.qualities) / len(r.qualities), 2) if r.qualities else 0,
        "Q20 이상 bp": sum(q >= 20 for q in r.qualities),
        "Q30 이상 bp": sum(q >= 30 for q in r.qualities),
    } for r in reads])


def direction_quality_evidence(reads, row):
    """실제 정렬의 각 염기 Q를 방향별로 센다. Gap 방향은 오류 방향으로 쓰지 않는다.

    R의 Q 배열도 서열과 함께 뒤집는다. 겹침 안의 염기 불일치에서만
    저품질 쪽 / Q30 이상 반대쪽이라는 비대칭 근거를 센다.
    동일 read의 여러 조건은 독립된 표본이나 성공 확률 근거가 아니다.
    """
    overlap = row['overlap']
    if overlap is None:
        return None
    condition = Condition(**row['condition'])
    f, r = [trim_read(read, condition)[0] for read in reads]
    rq = r.qualities[::-1] if overlap['reverse_orientation'] == 'Reverse complement' else r.qualities
    cursors = [overlap['forward_start'], overlap['reverse_start']]
    qualities = [f.qualities, rq]
    evidence = {role: {'bases': 0, 'q20': 0, 'weak_differences': 0}
                for role in ('F', 'R')}
    for fb, rb in zip(overlap['aligned_f'], overlap['aligned_r']):
        bases = (fb, rb)
        qs = [qualities[i][cursors[i]] if base != '-' else None
              for i, base in enumerate(bases)]
        for i, role in enumerate(('F', 'R')):
            if bases[i] != '-':
                evidence[role]['bases'] += 1
                evidence[role]['q20'] += int(bases[i] in 'ACGT' and qs[i] >= 20)
                cursors[i] += 1
        # 빈칸의 위치만으로 어느 방향의 측정이 잘못됐는지 판단하지 않는다.
        if '-' in bases or (fb == rb and fb in 'ACGT'):
            continue
        for i, role in enumerate(('F', 'R')):
            j = 1 - i
            if ((qs[i] < 20 or bases[i] not in 'ACGT')
                    and qs[j] >= 30 and bases[j] in 'ACGT'):
                evidence[role]['weak_differences'] += 1
    for values in evidence.values():
        values['q20_fraction'] = values['q20'] / values['bases'] if values['bases'] else 0.0
    return {'condition': row['condition']['label'], 'directions': evidence,
            'paired_bases': overlap['paired_bases'], 'connection': overlap['connection'],
            'high_quality_conflicts': overlap['q20_base_conflicts'],
            'q20_gap_regions': overlap['q20_gap_regions']}


def rerun_profiles(reads, rows):
    profiles = []
    for i, role in enumerate(('F', 'R')):
        read = reads[i]
        valid = [base in 'ACGT' and q >= 20 for base, q in zip(read.sequence, read.qualities)]
        longest = current = 0
        for accepted in valid:
            current = current + 1 if accepted else 0
            longest = max(longest, current)
        fractions = [row['quality_bases'][i] / row['lengths'][i] for row in rows
                     if row['lengths'][i] >= MIN_READ_BASES
                     and row['quality_bases'][i] >= MIN_Q20_READ_BASES]
        profiles.append({'direction': role, 'file_name': read.file_name,
                         'source_sha256': read.source_sha256,
                         'original_bases': len(read.sequence), 'original_q20': sum(valid),
                         'longest_continuous_q20': longest,
                         'max_retained_q20': max(row['quality_bases'][i] for row in rows),
                         'best_retained_q20_fraction': max(fractions, default=0.0)})
    return profiles


def recommend_rerun(reads, rows):
    """재반응 전의 관측만으로 검토안을 만든다. 입력과 기존 Contig 판정은 변경하지 않는다.

    실제 재반응 효과는 미검증이다. Q를 가상으로 올리거나 서열을 수정하지 않는다.
    실제 결과 입력 없이 AB1만으로 검토하며, 재반응 불필요를 확정하지 않는다.
    """
    labels=[r['condition']['label'] for r in rows]
    base={c.label for c in CONDITIONS}
    if (len(reads) != 2 or len(labels)!=len(set(labels))
            or set(labels) != base):
        raise ValueError(f'F/R 두 파일과 기본 {len(CONDITIONS)}개 조건의 분석 결과가 필요합니다.')
    profiles = rerun_profiles(reads, rows)
    local = [direction_quality_evidence(reads, row) for row in rows]
    local = [item for item in local if item is not None]
    joined = [row['condition']['label'] for row in rows if row['prediction']['generated']]
    result = {
        'rule_version': RERUN_RULE_VERSION,
        'profiles': profiles, 'local_evidence': local, 'predicted_joined_conditions': joined,
        'validation': '재반응 효과 미검증 · 서열과 Quality에 근거한 검토안',
        'thresholds': {'reference_q20_fraction': RERUN_REFERENCE_FRACTION,
                       'weak_q20_fraction': RERUN_WEAK_FRACTION,
                       'min_asymmetric_differences': RERUN_MIN_DIFFERENCES,
                       'min_supporting_conditions': RERUN_MIN_SUPPORTING_CONDITIONS},
    }

    def finish(code, label, reasons, next_step, evidence_type):
        result.update(code=code, label=label, reasons=reasons, next_step=next_step,
                      evidence_type=evidence_type)
        return result

    if joined:
        return finish('recheck_existing', '기존 데이터 재검토 우선',
                      [', '.join(joined) + ' 조건에서 Contig 생성이 예상됩니다.',
                       '생성 예측만으로 재반응 불필요를 확정하지 않습니다.'],
                      '해당 조건으로 실제 조립한 뒤 최종 품질 기준을 확인해 주세요.', '생성 예상 조건 있음')

    insufficient = [p['max_retained_q20'] < MIN_Q20_READ_BASES for p in profiles]
    if all(insufficient):
        return finish('both', 'F/R 양방향 재반응 검토',
                      [f"검토한 조건 중 가장 많이 남긴 경우에도 Q20 이상 염기가 F {profiles[0]['max_retained_q20']} bp, "
                       f"R {profiles[1]['max_retained_q20']} bp로, 두 방향 모두 최소 {MIN_Q20_READ_BASES} bp에 못 미칩니다."],
                      '양쪽 파형과 시료 상태를 먼저 확인해 주세요. 시료·정제 문제가 있으면 그 원인부터 조치해야 합니다.',
                      '양쪽 유효 서열 부족')
    # 품질이 높은 양쪽 자료가 반복해서 다르면 낮은 평균 Q만으로 방향을 고르지 않는다.
    conflicting = [x['condition'] for x in local
                   if x['paired_bases'] >= MIN_OVERLAP_BASES
                   and (x['high_quality_conflicts'] >= RERUN_MIN_DIFFERENCES
                        or min(x['q20_gap_regions'].values()) >= MIN_BIDIRECTIONAL_GAP_REGIONS)]
    if len(conflicting) >= RERUN_MIN_SUPPORTING_CONDITIONS:
        return finish('trace_review', '파형·시료 확인 우선',
                      [', '.join(conflicting) + ' 조건에서 품질이 뒷받침되는 서열 차이가 반복됩니다.',
                       '어느 한쪽이 잘못 읽혔다고 정렬만으로 정할 수 없습니다.'],
                      '양쪽 원본 파형, 샘플 짝, 프라이머와 시료 상태를 확인해 주세요. '
                      '정렬 차이만으로 Mix 또는 InDel을 확정하지 않습니다.', '양쪽 자료의 충돌')
    if sum(insufficient) == 1:
        weak = insufficient.index(True)
        good = 1 - weak
        if profiles[good]['best_retained_q20_fraction'] >= RERUN_REFERENCE_FRACTION:
            role, other = profiles[weak]['direction'], profiles[good]['direction']
            return finish(role.lower() + '_only', role + ' 우선 재반응 검토 · 단측 후보',
                          [f"{role}은 검토한 모든 조건에서 Q20 이상 염기가 {MIN_Q20_READ_BASES} bp 미만입니다.",
                           f"{other}은 이 최소 기준을 넘는 조건이 있고, 그중 품질이 가장 좋은 구간의 Q20 비중은 "
                           f"{profiles[good]['best_retained_q20_fraction']:.0%}입니다."],
                          f'기존 {other}이 필요한 구간을 충분히 읽었는지 확인한 후 {role} 단측을 검토해 주세요. '
                          '재반응 후 길이 회복과 연결 성공은 아직 예측할 수 없습니다.', '한쪽 유효 서열 부족')

    votes = {'F': [], 'R': []}
    both_weak = []
    for x in local:
        if x['paired_bases'] < MIN_OVERLAP_BASES or x['connection'] not in ('F → R', 'R → F'):
            continue
        sides = x['directions']
        for role, other in (('F', 'R'), ('R', 'F')):
            if (sides[role]['q20_fraction'] < RERUN_WEAK_FRACTION
                    and sides[other]['q20_fraction'] >= RERUN_REFERENCE_FRACTION
                    and sides[role]['weak_differences'] >= RERUN_MIN_DIFFERENCES):
                votes[role].append(x['condition'])
        if all(sides[role]['q20_fraction'] < RERUN_WEAK_FRACTION for role in ('F', 'R')):
            both_weak.append(x['condition'])
    if votes['F'] and votes['R']:
        return finish('hold', '판단 보류 · 조건별 방향 근거가 다름',
                      ['조건에 따라 품질이 약한 방향이 달라 단측을 고르기 어렵습니다.'],
                      '겹침 구간의 양쪽 파형을 함께 확인해 주세요.', '방향 근거 불일치')
    for role, other in (('F', 'R'), ('R', 'F')):
        if len(votes[role]) >= RERUN_MIN_SUPPORTING_CONDITIONS and not both_weak:
            return finish(role.lower() + '_only', role + ' 우선 재반응 검토 · 단측 후보',
                          [', '.join(votes[role]) + f' 조건에서 겹침 구간의 {role} 품질이 상대적으로 낮습니다.',
                           f'각 조건에서 {role}의 Q20 비중은 {RERUN_WEAK_FRACTION:.0%} 미만, '
                           f'{other}은 {RERUN_REFERENCE_FRACTION:.0%} 이상이며, '
                           f'{role}이 낮은 품질이고 {other}이 Q30 이상인 서로 다른 염기 위치가 '
                           f'{RERUN_MIN_DIFFERENCES}개 이상입니다.'],
                          f'해당 위치의 파형과 기존 {other}의 필요 구간을 확인한 뒤 {role} 단측을 검토해 주세요. '
                          '현재 품질 차이는 관찰되지만 재반응으로 개선될지는 아직 검증되지 않았습니다.',
                          '겹침 구간의 방향별 품질 차이')
    if len(both_weak) >= RERUN_MIN_SUPPORTING_CONDITIONS and not any(votes.values()):
        return finish('both', 'F/R 양방향 재반응 검토',
                      [', '.join(both_weak) + ' 조건의 겹침 구간에서 두 방향 모두 Q20 비중이 '
                       f'{RERUN_WEAK_FRACTION:.0%} 미만입니다.'],
                      '양쪽 파형과 시료 상태를 확인한 뒤 양방향을 검토해 주세요. '
                      '연결에 필요한 길이가 확보될지, 다른 조치가 필요한지도 함께 확인해야 합니다.',
                      '겹침 구간의 양쪽 품질 부족')
    if not local or max(x['paired_bases'] for x in local) < MIN_OVERLAP_BASES:
        return finish('hold', '판단 보류 · 연결 구간 근거 부족',
                      ['방향별 품질을 비교할 만큼 충분한 겹침을 찾지 못했습니다.'],
                      '프라이머·읽힌 구간·샘플 짝을 확인해 주세요. '
                      '겹침 부족만으로 어느 방향을 반복해야 할지 정할 수 없습니다.', '겹침 부족')
    return finish('hold', '판단 보류 · 단측 선택 근거 부족',
                  ['한 방향만 바꾸면 해결될 것이라고 제안할 만큼 품질 차이가 명확하지 않습니다.'],
                  '겹침 끝과 서열 차이가 있는 위치의 양쪽 파형을 확인해 주세요. '
                  '현재 결과만으로 재반응 생략이나 양방향 재반응을 확정하지 않습니다.', '방향 특정 어려움')


def plain_reason(reason, row):
    """기존 판정 규칙을 바꾸지 않고 그 의미를 쉬운 문장으로 설명한다."""
    o = row['overlap'] or {}
    rule = row['prediction'].get('decision_rule')
    if rule == 'qt30_shared_directional_gaps':
        shared = row['prediction']['rejection_evidence'][rule]
        regions = shared['gap_regions']
        return (f"전체 일치율은 {o['gap_identity']:.2f}%이지만, 30/10과 30/20에서 정렬 방법과 "
                f"동점 위치를 바꿔도 {regions[0]['kind'][0]} 쪽에 한 염기씩 차이 나는 구간이 "
                f"{len(regions)}곳 남습니다. 이 중 {shared['shared_q30_count']}곳은 최저 지지 품질도 "
                f"Q{CORE_CONFLICT_QUALITY_LIMIT} 이상이어서 Contig2로 예상합니다.")
    if rule == 'qt30_window20_gap_mismatch':
        evidence = row['prediction']['rejection_evidence'][rule]
        return (f"전체 일치율은 {o['gap_identity']:.2f}%이지만, 같은 점수의 배치에서 양방향에 걸쳐 "
                f"Gap {len(evidence['gap_regions'])}곳과 염기 불일치 1곳이 계속 남습니다. "
                "이 차이를 두 정렬 방식에서 모두 확인해 Contig2로 예상합니다.")
    if rule == 'qt30_window10_terminal_tie':
        tie = row['prediction']['rejection_evidence'][rule]
        return (f"끝을 빼면 Gap이 하나 줄지만, 양쪽 모두 Q20 이상인 일치도 {tie['q20_matches_lost']}개 사라집니다. "
                f"같은 점수로 끝을 유지하면 Gap 두 곳이 남고 충돌률은 {tie['full']['q20_conflict_rate']:.2%}로 "
                f"{tie['limit']:.0%} 기준을 넘어 Contig2로 예상합니다.")
    if rule == 'qt30_concentrated_gaps':
        evidence = row['prediction']['rejection_evidence'][rule]
        counts, strong = evidence['gap_counts'], evidence['q30_counts']
        return (f"전체 일치율은 {o['gap_identity']:.2f}%이지만, 동점 배치를 모두 확인해도 한 염기 차이가 "
                f"F 쪽 {counts['F']}곳, R 쪽 {counts['R']}곳에 남습니다. 그중 최저 지지 품질이 "
                f"Q{CORE_CONFLICT_QUALITY_LIMIT} 이상인 {sum(strong.values())}곳에는 같은 방향으로 "
                "가까이 반복되는 두 곳이 있어 Contig2로 예상합니다.")
    if rule == 'asymmetric_q20_gap_pair':
        counts = row['prediction']['rejection_evidence'][rule]['gap_counts']
        return (f"전체 충돌률은 낮지만 동점 배치를 바꿔도 Q20 이상으로 지지되는 Gap이 F {counts['F']}곳, "
                f"R {counts['R']}곳에 남습니다. 가까운 구간에 양방향 Q30 이상 차이도 있어 Contig2로 예상합니다.")
    if reason.startswith('20/10에서 같은 겹침의 최고 점수 배치를'):
        return ('기본 정렬에서는 연결할 수 있어 보였지만, 점수가 같은 배치를 모두 확인하니 두 방식 모두에서 '
                '대부분의 배치가 품질 충돌 기준을 넘었습니다. 보수적 정렬에서는 양쪽이 품질 좋게 읽었는데 '
                '서로 다른 염기가 항상 남아 Contig2로 예상합니다.')
    if reason.startswith('30/10에서 같은 겹침의 최고 점수 배치'):
        return ('전체 겹침은 잘 맞지만, 품질이 뒷받침하는 한 염기 길이 차이가 한쪽에서 반복되고 '
                '반대쪽에도 남았습니다. 같은 점수의 배치를 바꾸어도 차이가 해소되지 않아 Contig2로 예상합니다.')
    if reason.startswith('짧은 겹침의 양끝에 걸친 단염기 Gap 세 곳이'):
        return ('처음 맞춘 위치에서는 품질 기준을 넘는 차이가 하나처럼 보이지만, '
                '같은 점수의 위치를 비교해도 길이 차이 세 곳이 남습니다. '
                '더 엄격히 맞춰도 짧은 연결부 양끝의 차이가 유지되어 Contig2로 예상합니다.')
    if reason.startswith('짧은 겹침에 단염기 Gap 세 곳이'):
        return ('한 위치만 보면 품질 좋은 차이가 하나처럼 보이지만, 같은 점수로 맞는 위치를 바꾸면 '
                '차이가 여러 곳에서 품질 기준을 넘습니다. 더 엄격히 맞춰도 같은 방향의 길이 차이가 '
                '가깝게 반복되어 Contig2로 예상합니다.')
    if reason.startswith('모든 최고 점수의 기본·보수적 정렬에서 두 Gap의'):
        return ('끝부분을 더 잘라내지 않아도 연결 끝에 남는 염기가 허용 범위 안에 있습니다. 같은 점수의 모든 배치에서 '
                '두 길이 차이의 위치와 일정 수준의 품질 지지가 유지되어, 기존 혼합 품질 제한을 보완해 생성을 예상합니다.')
    if reason.startswith('같은 점수의 말단 차이는'):
        return ('끝의 염기 차이나 빈칸 배치가 달라져도, 짧은 끝부분을 제외하면 같은 중심 구간이 남습니다. '
                '모든 배치에서 이 중심의 길이 차이 두 곳과 품질 지지를 확인해 생성을 예상합니다.')
    if reason.startswith('짧은 겹침의 양끝을'):
        return ('겹치는 구간의 양끝까지 맞춰도 두 읽기가 모두 품질 좋게 일치하는 염기는 거의 늘지 않았습니다. '
                '끝부분을 빼고 다시 맞춰도 빈칸의 품질 판단이 배치에 따라 달라져 Contig2로 예상합니다.')
    if reason.startswith('짧은 겹침의 양끝에 낮은 품질의 Gap이 더 있고'):
        return ('양끝의 낮은 품질 부분을 제외해도 안쪽에 길이 차이 두 곳이 남고, '
                '그 사이 품질 좋게 이어지는 일치가 짧습니다. Contig2로 예상하며 원본 파형 확인이 필요합니다.')
    if reason.startswith('말단 Gap 제외 후에도 반대쪽 Gap 바깥의'):
        return ('끝의 작은 길이 차이를 제외해도 반대편 차이 바깥의 연속 품질 지지가 매우 짧습니다. '
                '기존 말단 보정만으로 연결하기 어려워 Contig2로 예상합니다.')
    if reason.startswith('동점 Gap 위치에 따라 말단 차이의 지지 Q 범위가'):
        return ('끝부분의 빈칸은 같은 점수의 위치에 따라 품질 판단이 달라집니다. '
                '짧은 끝을 제외해도 중심 일치와 바깥쪽 품질 지지가 남아, 기존 실제 사례를 근거로 생성을 예상합니다.')
    if reason.startswith('동점 Gap 배치에서 양끝의 짧은 차이를 제외해도'):
        return ('양끝의 불확실한 길이 차이를 제외해도 중심에 품질 좋은 일치와 한 곳의 길이 차이가 남습니다. '
                '실제 조립 사례를 바탕으로 제한적으로 생성을 예상합니다.')
    if reason.startswith('짧은 겹침의 반대 방향 Gap 쌍은 동점 배치에 따라'):
        return ('동일한 점수의 빈칸 위치를 비교해도 길이 차이 두 곳과 짧은 품질 지지가 남습니다. '
                '전체 일치율만으로 연결을 허용하지 않아 Contig2로 예상합니다.')
    if reason.startswith('긴 겹침에서 양방향 고품질 Gap과'):
        return ('긴 구간은 대부분 일치하지만 양쪽에서 품질이 높은 길이 차이와 연속된 염기 차이가 남습니다. '
                '다른 정렬 방식에서도 같은 위치에 차이가 유지되어 Contig2로 예상합니다. '
                '차이가 난 위치의 원본 파형을 함께 확인해 주세요.')
    if reason.startswith('양끝의 불안정한 단염기 Gap 쌍에서'):
        return ('짧은 연결 부위의 양끝에 길이 차이가 있습니다. 같은 점수로 맞는 빈칸 위치를 모두 비교하면 '
                '품질이 낮은 차이라고만 볼 수 없고, 바깥쪽의 연속 품질 지지도 부족합니다. '
                '한 위치의 낮은 Q값만으로 연결을 허용하지 않아 Contig2로 예상합니다.')
    if reason.startswith('가까운 반대 방향 단염기 Gap 두 개로'):
        return ('빈칸 두 개를 넣으면 잘 맞아 보이지만, 같은 read 구간을 다른 방식으로 맞추면 '
                '두 방향 모두 높은 품질로 읽은 염기 차이가 남습니다. 빈칸만으로 차이가 해소됐다고 '
                '보기 어려워 Contig2로 예상합니다. 원본 파형에서 해당 위치를 확인해 주세요.')
    if reason.startswith('짧은 겹침 양끝에 걸쳐'):
        return ('짧은 연결 구간의 앞뒤에 작은 길이 차이가 여러 곳 남습니다. 더 엄격하게 정렬해도 '
                '같은 차이가 유지되고 일부 위치의 품질 지지도 약해 Contig2로 예상합니다.')
    if reason.startswith('두 단염기 Gap이 보수적 정렬에도'):
        return ('작은 길이 차이 두 곳이 있지만 양쪽 바깥에서 품질 좋은 일치가 이어집니다. '
                '같은 염기 안의 다른 빈칸 배치와 품질 범위를 확인했고, 연결되지 않은 끝과 '
                '염기 불일치가 없어 제한적으로 생성을 예상합니다.')
    if '남은 서열이' in reason:
        return '품질이 낮은 부분을 제외한 뒤 남은 서열이 너무 짧아 연결을 평가하기 어렵습니다. ' + reason
    if 'Q20 이상 유효 염기가' in reason:
        return reason.replace('Q20 이상 유효 염기', '품질 기준(Q20)을 넘는 A/C/G/T 염기')
    if reason.startswith('말단 ') and '중심 겹침' in reason:
        e = row['prediction']['applied_corrections']['supported_terminal_q20_gap_core']
        return (f"끝부분 {e['excluded_columns']}칸을 제외해도 품질 좋은 일치가 {e['core_q20_matches']}개 남고, "
                '중심의 작은 길이 차이는 한 곳뿐입니다. 반복 염기 안의 다른 빈칸 배치도 확인해 '
                '연결을 허용했습니다. 실제 사례에 근거한 보완 기준입니다.')
    if reason.startswith('양쪽 Q20 지지가 절반 이상인 긴 겹침'):
        e = row['prediction']['rejection_evidence']['persistent_moderate_bidirectional_gaps']
        n = e['persistent_gap_regions']
        return (f"품질이 뒷받침되는 긴 겹침이지만, 글자 수 차이가 F 쪽 {n['F']}곳과 R 쪽 {n['R']}곳에 반복됩니다. "
                '더 엄격하게 비교해도 같은 위치의 차이가 유지되어 연결을 보류했습니다.')
    if reason.startswith('Q30 이상이 뒷받침하는 같은 방향의 Gap'):
        return '두 방향 모두 높은 품질로 읽었는데 글자 수 차이가 연속해서 남습니다. 긴 저품질 겹침을 허용하는 보완 기준을 적용하기 어려워 연결을 보류했습니다.'
    if reason.startswith('짧은 겹침에서 같은 방향의 단염기 Gap'):
        e = row['prediction']['rejection_evidence']['persistent_short_gap_mismatch']
        return (f"짧은 연결 구간에서 한쪽의 글자 수 차이가 {e['persistent_gap_regions']}곳 반복되고, "
                f"양쪽 품질이 뒷받침하는 염기 차이도 {e['persistent_q20_mismatches']}곳 남습니다. "
                '더 엄격하게 정렬해도 같은 위치의 차이가 유지되어 Contig2로 예상합니다. '
                '이 근거만으로 재반응할 방향을 확정하지는 않습니다.')
    if reason.startswith('저품질 말단 Gap을 포함한'):
        e = row['prediction']['applied_corrections']['supported_clipped_terminal_gap']
        return (f"끝의 불확실한 부분 {e['excluded_columns']}칸을 제외해도 양쪽이 품질 좋게 일치하는 "
                f"위치가 {e['core_q20_matches']}개 남습니다. 중심에는 작은 길이 차이 한 개만 남고 "
                "강한 품질 충돌이 없어, 실제 사례에서 보완한 기준으로 연결을 허용했습니다.")
    if reason.startswith('반대 방향 단염기 Gap 두 개의'):
        e = row['prediction']['applied_corrections']['supported_short_gap_pair']
        return (f"작은 길이 차이 두 곳 사이에서 양쪽이 품질 좋게 연속 일치한 구간이 {e['between_q20_run']} bp입니다. "
                "다른 정렬 방식에서도 이 근거가 유지되고 강한 품질 충돌이 없어, 보완 기준으로 연결을 허용했습니다.")
    if reason.startswith('같은 방향의 단염기 Gap 두 개가'):
        e=persistent_same_direction_gaps(o)
        return (f"한쪽 서열에서 글자 수 차이가 두 번 반복됩니다. 그 바깥에서 양쪽이 품질 좋게 연속 일치한 부분은 "
                f"{e['outer_q20_run']} bp뿐입니다. 전체 일치율이 높아도 이 끝부분의 연결 근거가 약해 Contig2로 예상합니다.")
    if reason.startswith('불안정한 말단 '):
        e = row['prediction']['applied_corrections']['supported_terminal_core']
        return (f"불확실한 끝부분을 제외해도 중심 {e['core_paired_bases']} bp가 겹치고, "
                f"양쪽 모두 품질 좋은 일치가 {e['core_q20_matches']}개 남습니다. "
                "중심에 품질 좋은 충돌이 없고 길이 차이도 적어, 보완 기준으로 연결을 허용했습니다.")
    if reason.startswith('연결에 필요한 겹침'):
        return f"F와 R이 같은 구간을 읽은 부분이 {o.get('paired_bases', 0)} bp로 짧습니다. 현재 기준은 {MIN_OVERLAP_BASES} bp 이상입니다."
    if reason.startswith('Gap 포함 일치율'):
        return f"두 서열을 맞춰 보았을 때 같은 염기의 비율은 {o['gap_identity']:.1f}%로, 현재 기준 {MIN_GAP_IDENTITY:g}%에 못 미칩니다. 빈칸도 차이로 셉니다."
    if reason.startswith('양쪽 Q20 이상 일치가'):
        return f"두 방향 모두 품질이 좋고 같은 염기를 읽은 위치가 {o['q20_matches']}개로, 현재 기준 {MIN_Q20_MATCHES}개에 못 미칩니다."
    if '충돌 비율이' in reason:
        return '두 방향 모두 품질이 좋은데 서로 다른 결과를 보이는 비율이 허용 범위를 넘었습니다. 어느 쪽이 맞는지는 원본 파형 확인이 필요합니다.'
    if '집중되어 있습니다' in reason:
        c = o['conflict_cluster']
        return f"짧은 구간에 품질이 뒷받침되는 차이 {c['count']}개가 몰려 있습니다. 전체 일치율이 높아도 이 구간 때문에 연결이 어려울 수 있습니다."
    if reason.startswith('Q20으로 지지되는 Gap'):
        return '두 서열의 글자 수가 맞지 않는 구간이 양쪽에 반복됩니다. 단순한 끝부분 품질 저하만으로 설명하기 어려워 연결을 보류했습니다.'
    if reason.startswith('연결 경계에 정렬되지 않은'):
        return f"서로 연결되어야 할 끝부분에 품질이 좋은 염기 {o['junction_q20']} bp가 대응되지 않고 남았습니다. 중간 일부만 비슷해도 전체 연결이 된 것은 아닙니다."
    if reason.startswith('연속 Gap이'):
        return f"두 서열의 길이를 맞추기 위해 넣은 빈칸이 연속 {o['longest_gap']}개로 깁니다. 이 차이를 확인해야 합니다."
    if reason.startswith('보수적 비교에도 Q20 이상 Gap'):
        t = persistent_weak_terminal_gap(o)
        return f"짧은 연결 부위의 길이 차이가 다른 정렬 방식에서도 남습니다. 품질이 낮은 차이 바깥쪽에서 양쪽이 연속으로 잘 읽힌 부분은 {t['outer_q20_run']} bp뿐이라, 연결 끝을 충분히 뒷받침하지 못합니다."
    if reason.startswith('보수적 비교보다 말단'):
        return '겹치는 끝을 더 길게 잡아도 양쪽이 확실히 같은 염기를 읽은 구간은 늘지 않았습니다. 불확실한 끝을 연결 근거로 쓰기 어려워 보류했습니다.'
    if reason.startswith('짧은 겹침에'):
        return '짧은 연결 구간에 두 군데 길이 차이가 있고, 그 사이 또는 바깥 끝부분을 뒷받침하는 품질이 부족합니다.'
    if reason.startswith('겹침 끝'):
        return '겹치는 구간의 끝부분에 품질이 낮은 차이가 모여 있고, 연결되지 않은 끝도 남아 있습니다. 연결 경계가 불확실합니다.'
    if reason.startswith('겹침 길이·일치율'):
        return '같은 구간을 읽은 길이, 염기 일치, 품질, 두 끝의 연결 상태가 현재 예측 기준을 통과했습니다.'
    if reason.startswith('긴 저품질 겹침의'):
        return '긴 겹침 안에 낮은 품질이 많지만, 연결 위치와 높은 품질의 차이를 따로 확인하는 보완 기준을 통과했습니다. 실제 조립 확인이 필요합니다.'
    if reason.startswith('연결 끝까지 정렬된') or reason.startswith('첫 Gap 앞 /'):
        return '작은 길이 차이는 있지만 연결 끝까지 맞춰지고 주변의 품질 근거가 있어, 기존 사례에서 보완한 기준으로 생성 가능성을 인정했습니다.'
    if reason.startswith('말단 ') and '비교에서' in reason:
        return '끝의 아주 짧은 불확실한 부분을 제외해 비교했을 때 연결 근거가 확보되었습니다. 기존 사례에서 보완한 기준이 적용되었습니다.'
    if row['prediction'].get('decision_rule') == 'long_low_quality':
        return (f"같은 구간 {o['paired_bases']} bp를 비교했고, 양쪽 모두 품질이 좋으면서 같은 염기를 읽은 곳은 "
                f"{o['q20_matches']}개입니다. 자세한 보완 기준은 기술 지표에서 볼 수 있습니다.")
    return reason


def plain_prediction_reasons(row):
    return list(dict.fromkeys(plain_reason(reason, row) for reason in row['prediction']['reasons']))


def review_export(rows, review):
    records = summary_rows(rows)
    display = rerun_display(review)
    for record, row in zip(records, rows):
        record.update({'쉬운 판정 설명': ' / '.join(plain_prediction_reasons(row)),
                       '재반응 검토': display['headline'], '재반응 판정 코드': review['code'],
                       'F 방향 안내': display['directions'][0]['status'],
                       'R 방향 안내': display['directions'][1]['status'],
                       '검토할 조합': display['combination'],
                       '재반응 근거': ' / '.join(review['reasons']),
                       '다음 확인 사항': review['next_step'], '검증 상태': review['validation'],
                       '재반응 기준 버전': review['rule_version']})
        for p in review['profiles']:
            record[p['direction'] + ' 파일 SHA256'] = p['source_sha256']
    return records


def rerun_display(review):
    """판정 코드를 F/R별 조치와 다음 조합으로 풀어 쓴다. 판단 기준은 바꾸지 않는다."""
    code = review['code']
    if code in ('f_only', 'r_only'):
        target, other = ('F', 'R') if code == 'f_only' else ('R', 'F')
        weak_reason = ('검토한 모든 조건에서 연결에 사용할 염기가 부족합니다.'
                       if review['evidence_type'] == '한쪽 유효 서열 부족'
                       else '겹침 구간에서 이 방향의 품질이 낮은 차이가 반복됩니다.')
        return {
            'headline': target + ' 우선 재반응 검토',
            'summary': f'{target}의 품질을 보완하는 방향부터 검토해 보세요.',
            'combination': f'새 {target} + 기존 {other}',
            'next_action': f'{target}만 재반응한다면, 새 {target}을 기존 {other}과 조립해 확인합니다.',
            'check': f'기존 {other}이 필요한 서열 구간을 충분히 읽었는지 먼저 확인해 주세요.',
            'directions': [
                {'role': role, 'status': '우선 재반응 후보' if role == target else '기존 파일 활용 검토',
                 'emphasis': role == target,
                 'reason': weak_reason if role == target else
                           '추천 근거가 되는 구간의 품질이 상대적으로 높습니다. 필요한 구간의 확보 여부는 확인이 필요합니다.'}
                for role in ('F', 'R')],
        }
    if code == 'both':
        reason = ('검토한 모든 조건에서 연결에 사용할 염기가 부족합니다.'
                  if review['evidence_type'] == '양쪽 유효 서열 부족'
                  else '연결 구간에서 품질이 낮은 부분이 많습니다.')
        return {
            'headline': 'F + R 양방향 재반응 검토',
            'summary': '현재는 한쪽만 보완하는 방향을 제안하기 어렵습니다.',
            'combination': '새 F + 새 R',
            'next_action': '양쪽 파형과 시료 상태를 확인한 뒤, 두 방향의 재반응을 검토합니다.',
            'check': '시료·정제 문제가 있다면 같은 반응을 반복하기 전에 그 원인부터 조치해 주세요.',
            'directions': [{'role': role, 'status': '재반응 검토 대상', 'emphasis': True,
                            'reason': reason} for role in ('F', 'R')],
        }
    if code == 'recheck_existing':
        conditions = ', '.join(review['predicted_joined_conditions'])
        return {
            'headline': '재반응 전 기존 데이터로 조립 확인',
            'summary': f'{conditions} 조건에서 연결이 예상됩니다. 먼저 현재 파일로 실제 조립 결과를 확인해 보세요.',
            'combination': '기존 F + 기존 R',
            'next_action': f'{conditions} 조건으로 조립하고, 생성된 결과의 최종 품질을 확인합니다.',
            'check': '실제로 모든 조건에서 Contig2가 나왔다면 예측과 다른 사례입니다. 이 안내만으로 재반응을 생략하지 마세요.',
            'directions': [{'role': role, 'status': '현재 파일로 조립 확인', 'emphasis': False,
                            'reason': '기존 F/R 조합에서 연결 가능성이 예측되었습니다.'} for role in ('F', 'R')],
        }
    if code == 'trace_review':
        return {
            'headline': '재반응 전 양쪽 파형 확인',
            'summary': '품질이 높은 구간에서도 F와 R의 결과가 달라, 어느 쪽을 다시 해야 할지 고르기 어렵습니다.',
            'combination': '재반응 방향 선택 보류',
            'next_action': '정렬 상세의 ‘원본 파형에서 확인할 위치’를 열어 F와 R을 함께 확인합니다.',
            'check': '샘플 짝·프라이머·시료 상태도 확인해 주세요. 정렬 차이만으로 혼합이나 삽입·결실을 확정하지 않습니다.',
            'directions': [{'role': role, 'status': '차이 난 위치 확인', 'emphasis': False,
                            'reason': '반대 방향과 다르게 읽힌 위치의 원본 파형을 확인해야 합니다.'} for role in ('F', 'R')],
        }
    if review['evidence_type'] == '겹침 부족':
        summary = '연결 구간이 부족해 어느 방향을 보완해야 할지 비교하기 어렵습니다.'
        check = '프라이머가 읽는 구간과 샘플 짝을 먼저 확인해 주세요.'
    elif review['evidence_type'] == '방향 근거 불일치':
        summary = '조건에 따라 품질이 약한 방향이 달라, F 또는 R을 우선 선택하기 어렵습니다.'
        check = '조건별 겹침 위치와 양쪽 원본 파형을 함께 확인해 주세요.'
    else:
        summary = '한쪽만 다시 하면 해결될 것으로 제안할 만큼 방향별 품질 차이가 뚜렷하지 않습니다.'
        check = '겹침 끝과 차이가 난 위치의 파형을 확인해 주세요. 양방향 재반응이 꼭 필요하다는 뜻도 아닙니다.'
    return {
        'headline': 'F/R 중 재반응 방향 선택 어려움', 'summary': summary,
        'combination': '재반응 방향 선택 보류',
        'next_action': '판정 근거와 원본 파형을 확인한 뒤 재반응 방향을 결정합니다.',
        'check': check,
        'directions': [{'role': role, 'status': '우선순위 판단 보류', 'emphasis': False,
                        'reason': '현재 자료로는 이 방향을 다시 했을 때의 이점을 구분하기 어렵습니다.'}
                       for role in ('F', 'R')],
    }


def render_rerun_details(review, display):
    st.markdown('##### F/R 방향별 점검')
    profiles = {p['direction']: p for p in review['profiles']}
    for direction in display['directions']:
        st.markdown(f"**{direction['role']} · {direction['status']}**  \n{direction['reason']}")
    st.caption(display['check'])
    with st.expander('재반응 검토 근거와 품질 수치'):
        st.markdown('\n'.join('- ' + reason for reason in review['reasons']))
        st.dataframe(pd.DataFrame([
            {'방향': p['direction'], '원본 (bp)': p['original_bases'], '원본 Q20 (bp)': p['original_q20'],
             '최대 잔존 Q20 (bp)': p['max_retained_q20'], '원본 최장 연속 Q20 (bp)': p['longest_continuous_q20']}
            for p in profiles.values()
        ]), hide_index=True, width='stretch')
        if review['local_evidence']:
            table = []
            for item in review['local_evidence']:
                f, r = item['directions']['F'], item['directions']['R']
                table.append({"조건": item['condition'], "같은 구간을 비교한 길이(bp)": item['paired_bases'],
                              "겹침의 F Q20 비중": f"{f['q20_fraction']:.0%}",
                              "겹침의 R Q20 비중": f"{r['q20_fraction']:.0%}",
                              "F가 저품질·R이 Q30 이상인 차이(개)": f['weak_differences'],
                              "R이 저품질·F가 Q30 이상인 차이(개)": r['weak_differences']})
            st.dataframe(pd.DataFrame(table), hide_index=True, width='stretch')
        st.caption(f"겹침을 근거로 단측 재반응을 검토할 때는 해당 방향 Q20 비중이 {RERUN_WEAK_FRACTION:.0%} 미만, "
                   f"반대 방향은 {RERUN_REFERENCE_FRACTION:.0%} 이상이어야 합니다. 품질 차이가 있는 염기가 "
                   f"{RERUN_MIN_DIFFERENCES}개 이상인 같은 패턴이 {RERUN_MIN_SUPPORTING_CONDITIONS}개 이상의 조건에서 확인되어야 합니다.")
        st.caption('Gap 방향만으로 재반응 방향을 정하지 않습니다. 같은 파일에서 계산한 여러 조건은 독립 표본이 아니며, 실제 재반응 효과는 별도로 확인합니다.')


def explain_metrics(row):
    o = row['overlap']
    if not o:
        return []
    return [
        {"살펴본 내용": "같은 구간을 읽은 길이", "이번 결과": f"{o['paired_bases']} bp",
         "뜻": "두 방향에서 공통으로 비교할 수 있는 염기 수입니다. 빈칸은 길이에 포함하지 않습니다."},
        {"살펴본 내용": "전체 일치율", "이번 결과": f"{o['gap_identity']:.1f}%",
         "뜻": "두 서열을 나란히 놓았을 때 같은 염기의 비율입니다. 빈칸도 차이로 계산합니다."},
        {"살펴본 내용": "품질이 좋은 공통 염기", "이번 결과": f"{o['q20_matches']}개",
         "뜻": "F와 R이 같은 염기를 읽었고, 두 방향 모두 Q20 이상인 위치입니다."},
        {"살펴본 내용": "품질이 좋은데 서로 다른 결과", "이번 결과": f"{o['q20_conflicts']}개",
         "뜻": "높은 품질이 차이를 뒷받침하는 위치입니다. 어느 방향이 틀렸다는 뜻은 아닙니다."},
        {"살펴본 내용": "길이를 맞추려고 넣은 빈칸(Gap)", "이번 결과": f"{o['gaps']}개",
         "뜻": "한쪽에 대응되는 염기가 없어 빈칸을 넣었습니다. 실제 삽입·결실로 확정한 것은 아닙니다."},
        {"살펴본 내용": "연결 끝에서 대응하지 않는 염기", "이번 결과": f"{o['junction_unaligned']} bp · 이 중 Q20 이상 {o['junction_q20']} bp",
         "뜻": "서로 이어져야 할 끝부분에 남은 염기입니다. 최종 Contig에서 제거할 길이라는 뜻은 아닙니다."},
    ]


def original_event_positions(row):
    o = row['overlap']
    names = {'F Gap': 'F 쪽 빈칸(길이 차이)', 'R Gap': 'R 쪽 빈칸(길이 차이)',
             '모호한 염기': 'A/C/G/T로 확정하지 못한 염기', '염기 불일치': '서로 다른 염기'}
    records = []
    for e in o['events']:
        f, r = e['f_position'], e['r_position']
        f_original = row['trim_metadata'][0]['start_1based'] + f - 1 if f is not None else None
        if r is not None:
            offset = row['lengths'][1] - r if o['reverse_orientation'] == 'Reverse complement' else r - 1
            r_original = row['trim_metadata'][1]['start_1based'] + offset
        else:
            r_original = None
        records.append({'정렬에서의 위치': e['column'], '관찰한 차이': names.get(e['kind'], e['kind']),
                        '원본 F 위치': str(f_original) if f_original is not None else '빈칸',
                        '원본 R 위치': str(r_original) if r_original is not None else '빈칸',
                        '차이를 뒷받침하는 Q': e['support_q']})
    return records


def render_alignment_detail(row):
    with st.expander("정렬 상세와 검사 지표"):
        st.caption("아래는 프로그램이 비교한 정렬입니다. 실제 조립 출력에서 사용하는 위치와 다를 수 있습니다.")
        o = row['overlap']
        metrics = explain_metrics(row)
        if metrics:
            st.dataframe(pd.DataFrame(metrics), hide_index=True, width="stretch")
        if not o:
            st.write("표시할 정렬이 없습니다. 남은 서열의 길이와 품질을 먼저 확인해 주세요.")
        else:
            if o['reverse_orientation'] == 'Reverse complement':
                st.write("R은 F와 같은 방향에서 비교할 수 있도록 순서를 뒤집고 상보 염기로 바꿨습니다. 원본 파일은 바꾸지 않습니다.")
            else:
                st.write("R을 원본 방향으로 놓았을 때 더 잘 맞아 그 비교를 표시합니다.")
            if o['connection'] in ('F → R', 'R → F'):
                st.write("연결 배치: **" + o['connection'] + "**. 화살표 순서로 두 읽기 구간이 이어지는 배치입니다.")
            else:
                st.write("연결 배치: **" + o['connection'] + "**. 한 읽기 구간이 다른 구간 안에 들어가는 배치입니다.")
            st.write("**정렬 읽는 법:** 위 줄은 F, 아래 줄은 방향을 맞춘 R입니다. "
                     "가운데 `|`는 같은 염기, `.`은 다른 염기, `?`는 확정하기 어려운 염기입니다. "
                     "서열 안의 `-`는 길이를 맞추기 위해 넣은 빈칸(Gap)입니다.")
            st.caption("빈칸이 생긴 방향이 재반응해야 할 방향이라는 뜻은 아닙니다. 이 정렬만으로 Mix·InDel을 확정할 수 없습니다.")
            st.code(alignment_preview(o, width=70), language=None)
            core = o.get('core_alignment')
            if core:
                st.write("**끝부분을 더 엄격하게 비교한 정렬**")
                st.write("같은 입력을 다른 정렬 점수로 다시 비교했습니다. 어느 한쪽을 고쳐서 만든 결과가 아니며, "
                         "끝을 조금 다르게 잡아도 연결 근거가 유지되는지 보는 참고 자료입니다.")
                st.write(f"겹침 {core['paired_bases']} bp · 빈칸 {core['gaps']}개 · 연결 끝에서 대응하지 않는 염기 {core['junction_unaligned']} bp")
                st.code(alignment_preview(core, width=70), language=None)
            rejected = row['prediction'].get('rejection_evidence', {})
            compensation = rejected.get('compensating_gap_conflicts')
            tie = rejected.get('qt30_window10_terminal_tie')
            if tie:
                st.write('**30/10 말단 제외 전후 비교**')
                st.dataframe(pd.DataFrame([
                    {'보수적 정렬': label, '점수': tie['conservative_score'], '동점 배치 수': tie['checked'][key],
                     '겹침 (bp)': tie[key]['paired_bases'], '양쪽 Q20 일치': tie[key]['q20_matches'],
                     'Q20 Gap 충돌': tie[key]['q20_gap_conflicts'],
                     'Q20 충돌률': f"{tie[key]['q20_conflict_rate']:.2%}"}
                    for key, label in [('full', '말단 유지'), ('clipped', '말단 제외')]
                ]), hide_index=True, width='stretch')
                st.caption(f"말단을 유지한 동점 배치의 최저 지지 품질은 F Gap Q{tie['gap_min_q']['F Gap']}, "
                           f"R Gap Q{tie['gap_min_q']['R Gap']}입니다. 양쪽 Q20 일치를 보존하는 배치로 판정했습니다.")
            shared = rejected.get('qt30_shared_directional_gaps')
            if shared:
                st.write('**30/10과 30/20에서 같은 위치에 남는 단염기 Gap**')
                st.caption('확인한 최고 점수 배치 수: ' + ' · '.join(
                    f"{label} 기본 {counts['main']:,}개, 보수적 {counts['conservative']:,}개"
                    for label, counts in shared['checked'].items()))
                st.dataframe(pd.DataFrame([
                    {'Gap 방향': g['kind'], '현재 정렬 열': f"{g['first_column']}–{g['last_column']}",
                     '반대쪽 원본 위치': f"{g['source_read']} {g['source_range'][0]}–{g['source_range'][1]}",
                     '최저 지지 Q': g['min_support_q'], '최고 지지 Q': g['max_support_q']}
                    for g in shared['gap_regions']
                ]), hide_index=True, width='stretch')
                st.caption('범위는 한 염기 차이를 놓을 수 있는 동점 위치입니다. 한 구간은 한 번만 셉니다.')
            concentrated = rejected.get('qt30_concentrated_gaps')
            asymmetric = rejected.get('asymmetric_q20_gap_pair')
            gap_mismatch = rejected.get('qt30_window20_gap_mismatch')
            if gap_mismatch:
                checked = gap_mismatch['checked']
                event = gap_mismatch['base_mismatch']
                st.write('**30/20 동점 배치에 남는 Gap과 염기 불일치**')
                st.caption(f"기본 {checked['main']:,}개 · 보수적 {checked['conservative']:,}개를 비교했습니다. "
                           f"정렬 {event['column']}열에서 같은 염기 쌍의 불일치가 유지됩니다. "
                           f"두 방향 중 낮은 품질은 Q{event['support_q']}입니다.")
            if asymmetric:
                checked = asymmetric['checked']
                left, right = asymmetric['strong_pair_columns']
                st.write('**동점 배치에서도 Q20 이상으로 남는 Gap**')
                st.caption(f"기본 {checked['main']:,}개 · 보수적 {checked['conservative']:,}개를 비교했습니다. "
                           f"정렬 {left}–{right}열 안에 서로 반대 방향인 Q30 이상 Gap이 있습니다.")
            if concentrated:
                checked = concentrated['checked']
                left, right = concentrated['strong_pair_columns']
                counts = concentrated['q30_counts']
                st.write('**30 단독 조건에서 반복되는 단염기 Gap**')
                st.caption(f"기본 {checked['main']:,}개 · 보수적 {checked['conservative']:,}개를 비교했습니다. "
                           f"최저 지지 Q{CORE_CONFLICT_QUALITY_LIMIT} 이상은 F {counts['F']}곳, R {counts['R']}곳입니다. "
                           f"정렬 {left}–{right}열에 같은 방향의 두 곳이 있습니다.")
            if asymmetric or gap_mismatch or concentrated:
                st.dataframe(pd.DataFrame([
                    {'Gap 방향': g['kind'], '가능한 정렬 열': f"{g['first_column']}–{g['last_column']}",
                     '최저 지지 Q': g['min_support_q'], '최고 지지 Q': g['max_support_q']}
                    for g in (asymmetric or gap_mismatch or concentrated)['gap_regions']
                ]), hide_index=True, width='stretch')
            tied_conflicts = rejected.get('qt20_window10_tied_conflict')
            if tied_conflicts:
                st.write('**20/10 동점 배치의 Q20 충돌 비교**')
                limit = tied_conflicts['limit']
                items = []
                for name, k in [('기본 정렬', 'main_ties'), ('보수적 정렬', 'core_ties')]:
                    e = tied_conflicts[k]
                    lo, hi = e['conflict_rate_range']
                    items.append({'방식': name, '선택 배치 충돌률': f"{e['selected_conflict_rate']:.2%}",
                                  '동점 배치의 충돌률 범위': f'{lo:.2%}–{hi:.2%}',
                                  f'{limit:.0%} 초과 배치': f"{e['above_limit']:,} / {e['tied_alignments']:,}"})
                st.dataframe(pd.DataFrame(items), hide_index=True, width="stretch")
                st.caption('같은 읽기 구간을 같은 점수로 정렬한 배치들입니다. 충돌률은 Q20 지지가 있는 위치 중 '
                           '충돌의 비중으로, 조립 실패 확률을 뜻하지 않습니다.')
            repeated_gaps = rejected.get('qt30_window10_repeated_gap')
            if repeated_gaps:
                checked = repeated_gaps['checked']
                st.write('**30/10 동점 배치에 남은 Gap**')
                st.caption(f"기본 {checked['main']:,}개 · 보수적 {checked['conservative']:,}개에 공통으로 남은 "
                           "차이입니다. 지지 Q는 같은 염기 안에서 Gap이 옮겨갈 수 있는 범위를 포함합니다.")
                st.dataframe(pd.DataFrame([
                    {'Gap 방향': g['kind'], '현재 정렬 열': g['column'],
                     '최저 지지 Q': g['min_support_q'], '최고 지지 Q': g['max_support_q']}
                    for g in repeated_gaps['gap_regions']
                ]), hide_index=True, width="stretch")
            if compensation and core:
                st.write('**반대 방향 Gap 배치와 비교한 고품질 염기 차이**')
                st.caption('같은 read의 같은 양끝 구간을 비교한 결과입니다. 아래는 보수적 배치에서 두 방향 모두 Q30 이상인 염기 차이의 원본 위치입니다.')
                events=[e for block in compensation['blocks'] for e in block['q30_mismatch_events']]
                comparison_row={**row,'overlap':{**core,'events':events}}
                st.dataframe(pd.DataFrame(original_event_positions(comparison_row)),hide_index=True,width="stretch")
            persistent_strong = row['prediction'].get('rejection_evidence', {}).get('persistent_strong_gap_and_adjacent_mismatches')
            if persistent_strong:
                st.write('**두 정렬에 남는 고품질 Gap과 연속 염기 차이**')
                st.caption('반복 염기에서 가능한 동점 Gap 위치의 최소 지지 Q도 30 이상인 구간과 '
                           '연속 Q20 불일치를 표시합니다. 이 패턴만으로 Mix 또는 InDel을 확정하지 않습니다.')
                events = ([g['main_event'] for g in persistent_strong['shared_gaps']]
                          + persistent_strong['adjacent_mismatch_events'])
                comparison_row = {**row, 'overlap': {**o, 'events': sorted(events, key=lambda e: e['column'])}}
                st.dataframe(pd.DataFrame(original_event_positions(comparison_row)), hide_index=True, width="stretch")
            tied_evidence = row['prediction'].get('applied_corrections', {}).get('supported_terminal_q20_gap_core', {})
            if tied_evidence.get('used_tied_core'):
                st.write('**판정에 사용한 동점 중심 정렬**')
                st.caption('위의 보수적 정렬과 최고 점수가 같은 다른 Gap 배치입니다. 기본 정렬은 유지하며, 이 후보도 같은 위치·품질 기준을 모두 통과한 경우에만 사용합니다.')
                st.code(alignment_preview(tied_evidence['core_alignment'], width=70), language=None)
            flanked = row['prediction'].get('applied_corrections', {}).get('supported_flanked_mixed_gap_pair', {})
            if flanked.get('used_tied_alignment'):
                st.write('**양쪽 바깥 지지를 확인한 동점 Gap 배치**')
                st.caption('두 점수의 최고 정렬에 모두 존재하는 같은 배치입니다. 기본 정렬과 원본 Quality는 유지합니다.')
                st.code(alignment_preview(flanked['alignment'],width=70),language=None)
            if o['events']:
                st.write("**원본 파형에서 확인할 위치**")
                st.caption("위치는 업로드한 AB1의 원본 염기 순서로, 1부터 셉니다. R의 방향 변환과 품질 절단을 되돌려 표시했습니다. 빈칸에는 대응 염기 위치가 없습니다.")
                st.dataframe(pd.DataFrame(original_event_positions(row)), hide_index=True, width="stretch")
                st.caption("‘차이를 뒷받침하는 Q’는 양쪽 품질 중 보수적인 값을 사용합니다. 빈칸은 반대편 인접 염기의 품질도 함께 봅니다.")
            ambiguity = o.get('unstable_terminal_gap_pair')
            if ambiguity:
                st.write('**같은 점수의 Gap 배치에서 확인한 품질 범위**')
                st.caption('아래 최댓값은 확정된 고품질 충돌 수가 아닙니다. 동일 점수 배치 간 품질 판단이 달라지는 범위입니다.')
                st.dataframe(pd.DataFrame([{'Gap 방향': g['kind'], '최저 지지 Q': g['min_support_q'],
                    '최고 지지 Q': g['max_support_q']} for g in ambiguity['gap_support_ranges']]),
                    hide_index=True, width="stretch")
                anchors = ambiguity['best_outer_q20_anchors']
                st.write(f"동점 배치 {ambiguity['main_tied_alignments_checked']}개에서 확인한 바깥 연속 Q20 일치의 최댓값: "
                         f"앞 {anchors['left']} bp · 뒤 {anchors['right']} bp")
            anchors, pair = o['gap_outer_q20_anchors'], o.get('opposing_gap_pair')
            st.write(f"빈칸 바깥에서 두 방향 모두 Q20 이상으로 연속 일치한 길이: 앞 {anchors['left']} bp · 뒤 {anchors['right']} bp")
            if pair:
                st.write(f"서로 반대 방향의 빈칸 두 개 사이에서 두 방향 모두 Q20 이상으로 연속 일치한 최장 길이: {pair['between_q20_run']} bp")
            evidence = long_overlap_evidence(o)
            st.write(f"양쪽 Q30 이상이 뒷받침하는 차이: {evidence['q30_conflicts']}개")
            if o['paired_bases'] > MAX_SHORT_GAP_PAIR_BASES:
                st.write("긴 저품질 겹침에 적용하는 보완 기준:")
                st.dataframe(pd.DataFrame([
                    {'기술 항목': name, '현재 기준 충족': '예' if passed else '아니요'}
                    for name, passed in evidence['checks'].items()
                ]), hide_index=True, width="stretch")
        st.write("**기존 판정 기준의 상세 기록**")
        for reason in row['prediction']['reasons']:
            st.write("• " + reason)
        if row['prediction'].get('standard_reasons'):
            st.write("보완 기준 적용 전에 부족했던 항목:")
            for reason in row['prediction']['standard_reasons']:
                st.write("• " + reason)
        st.caption("예측 기준은 제공된 실제 사례로 보완한 규칙입니다. 사내 조립기의 내부 규칙과 완전히 같거나 새 샘플에서 검증된 정확도라는 뜻은 아닙니다.")


APP_STYLE = """
<style>
div[data-testid="stMainBlockContainer"] {max-width: 70rem; padding-top: 2.75rem;}
div[data-testid="stMainBlockContainer"] h1 {font-size: 2rem; line-height: 1.2;}
.st-key-analyze_button button:not(:disabled) {background: #255772; border-color: #255772; color: #fff;}
.st-key-analyze_button button:not(:disabled):hover {background: #1c4358; border-color: #1c4358;}
.ct-heading {margin: 0 0 .26rem; font-size: 1.33rem; font-weight: 650; line-height: 1.35;}
.ct-summary {margin: 0 0 .66rem; font-size: .9rem; line-height: 1.45;}
.ct-summary strong {font-weight: 650;}
.ct-result-scroll {
    overflow-x: auto; border: 1px solid #d9e0e7; border-radius: .55rem;
    background: #fff; color: #1b2a39; margin-bottom: .16rem;
}
.ct-result-scroll:focus-visible {outline: 2px solid #315d91; outline-offset: 2px;}
.ct-results {border-collapse: collapse; border-spacing: 0; width: 100%; min-width: 37rem;
    font-size: .9rem; font-variant-numeric: tabular-nums; line-height: 1.5;}
.ct-results th, .ct-results td {padding: .42rem .72rem; text-align: left; white-space: nowrap;}
.ct-results thead th {background: #f2f5f8; color: #34485d; font-size: .83rem; font-weight: 650;}
.ct-results tbody tr > * {border-top: 1px solid #e5eaf0;}
.ct-results tbody th {font-weight: 650; background: #fff;}
.ct-results th:first-child {position: sticky; left: 0; z-index: 1;}
.ct-results .ct-number {text-align: right;}
.ct-results .ct-missing {color: #657485;}
.ct-status {
    display: inline-block; padding: .1rem .46rem; border-radius: .32rem;
    font-size: .82rem; font-weight: 650; line-height: 1.6;
}
.ct-joined {color: #185844; background: #e9f4ef;}
.ct-separate {color: #814114; background: #f8eee2;}
.ct-insufficient {color: #445469; background: #edf0f3;}
.ct-check {display: inline-block; font-size: .75rem; color: #8b411b;
    margin-left: .45rem; white-space: normal;}
.ct-mobile-note {display:none; margin: .24rem 0 0; color: inherit; font-size:.77rem; opacity:.78;}
@media (max-width: 700px) {
    div[data-testid="stMainBlockContainer"] {padding-top: 2.6rem;}
    .ct-results th, .ct-results td {padding: .42rem .55rem;}
    .ct-mobile-note {display:block;}
}
</style>
"""


def render_comparison(rows):
    joined = [r['condition']['label'] for r in rows if r['prediction']['generated']]
    caption = (f"<strong>생성 예상 {len(joined)} / {len(rows)}</strong> · {escape(', '.join(joined))}"
               if joined else f"<strong>생성 예상 0 / {len(rows)}</strong>")

    def cell(value):
        if value is None:
            return '<td class="ct-number ct-missing">—</td>'
        return '<td class="ct-number">' + escape(value) + '</td>'

    body = []
    for row in rows:
        prediction = row['prediction']
        overlap = row['overlap']
        span = row['assembly_support']['estimated_span_bp']
        state = prediction['state']
        css = state if state in ('joined', 'separate', 'insufficient') else 'insufficient'
        status = f'<span class="ct-status ct-{css}">{escape(prediction["label"])}</span>'
        if prediction.get('alignment_review'):
            status += '<span class="ct-check">정렬 확인</span>'
        body.append(f'<tr><th scope="row">{escape(row["condition"]["label"])}</th><td>{status}</td>'
                    + cell(f'{span:,} bp' if span is not None else None)
                    + cell(f'{overlap["paired_bases"]:,} bp' if overlap else None)
                    + cell(f'{overlap["gap_identity"]:.1f}%' if overlap else None)
                    + cell(f'{overlap["q20_matches"]:,}' if overlap else None) + '</tr>')

    st.html(f'<section aria-labelledby="ct-title"><h2 class="ct-heading" id="ct-title">조건별 예측</h2>'
            f'<p class="ct-summary">{caption}</p>'
            '<div class="ct-result-scroll" role="region" aria-label="조건별 비교표" tabindex="0">'
            '<table class="ct-results" aria-label="조건별 Contig 예측">'
            '<thead><tr><th scope="col">조건</th><th scope="col">예측 결과</th>'
            '<th scope="col" class="ct-number">예상 연결 길이</th><th scope="col" class="ct-number">겹침</th>'
            '<th scope="col" class="ct-number">일치율</th><th scope="col" class="ct-number">양쪽 Q20 일치</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
            '<p class="ct-mobile-note">표를 좌우로 밀어 나머지 지표를 볼 수 있습니다.</p></section>')
    st.caption('Contig2: 단일 Contig로 연결되지 않을 것으로 예상 · No contig: 연결에 쓸 길이 또는 품질 부족')
    st.caption('연결 길이는 모델 추정값입니다. 일치율은 Gap을 포함하며, 양쪽 Q20 일치는 F와 R 모두 Q20 이상인 동일 염기의 수입니다.')


def render_condition_detail(rows):
    labels = [r['condition']['label'] for r in rows]
    selected = st.selectbox('자세히 볼 조건', labels, key='details_condition', width=220)
    row = next(r for r in rows if r['condition']['label'] == selected)
    cond, prediction = row['condition'], row['prediction']
    new_qt = f"New QT 검사 창 {cond['window_size']} bp" if cond['new_qt_enabled'] else 'New QT 미사용'
    st.markdown(f"**{selected} · {prediction['label']}**")
    st.caption(f"QT {cond['qt']} · {new_qt}")
    st.markdown('\n'.join('- ' + reason for reason in plain_prediction_reasons(row)))
    if prediction.get('alignment_review'):
        st.warning(prediction['alignment_review']['message'])
    if prediction.get('standard_reasons') or prediction.get('applied_corrections'):
        st.caption('실제 조립 사례에 근거한 보완 기준이 적용됐습니다.')

    st.markdown('##### 품질 절단 후 읽기')
    trim_rows = []
    for role, meta, count in zip(('F', 'R'), row['trim_metadata'], row['quality_bases']):
        start, end = meta['start_1based'], meta['end_1based']
        trim_rows.append({'방향': role, '원본 길이 (bp)': meta['original_bases'],
                          '사용한 원본 위치': f'{start:,}–{end:,}' if start is not None else '—',
                          '사용 길이 (bp)': meta['retained_bases'], 'Q20 이상 A/C/G/T (bp)': count})
    st.dataframe(pd.DataFrame(trim_rows), hide_index=True, width='stretch')
    support = row['assembly_support']
    if support['estimated_span_bp']:
        length = f"예상 연결 {support['estimated_span_bp']:,} bp · 두 읽기 겹침 {support['paired_bases']:,} bp ({support['two_read_fraction']:.1%})"
        if support['length_deficit_bp']:
            length += f" · 이번 최장 예상보다 {support['length_deficit_bp']:,} bp 짧음"
        st.caption(length + ' · 두 읽기 겹침 비중은 모델 기준입니다.')
    render_alignment_detail(row)


def render_original_quality(reads):
    st.dataframe(quality_summary(reads).rename(columns={'Read': '방향', '길이': '원본 길이 (bp)'}),
                 hide_index=True, width='stretch')
    data = pd.DataFrame({read.name: pd.Series(read.qualities) for read in reads})
    data.index = pd.RangeIndex(start=1, stop=len(data) + 1, name='원본 염기 위치')
    st.line_chart(data, x_label='원본 염기 위치', y_label='Quality', height=260)
    st.caption('F와 R을 각 파일의 원래 읽기 방향으로 표시합니다. 형광 피크 파형은 아닙니다.')


def render_result(rows, reads):
    review = recommend_rerun(reads, rows)
    display = rerun_display(review)
    render_comparison(rows)
    with st.container(border=True, key='rerun_summary'):
        st.markdown(f"**{display['headline']}**")
        st.write(display['next_action'])
        st.caption('검토 조합: ' + display['combination'])

    details_tab, rerun_tab, quality_tab = st.tabs(['판정 근거', '재반응 상세', '원본 품질'])
    with details_tab:
        render_condition_detail(rows)
    with rerun_tab:
        render_rerun_details(review, display)
    with quality_tab:
        render_original_quality(reads)

    snapshot = {'schema_version': 3, 'app_version': APP_VERSION,
                'recommendation': review, 'display': display, 'conditions': rows,
                'note': 'AB1의 서열·품질에 근거한 검토 기록입니다. 실제 재반응 효과를 검증한 기록은 아닙니다.'}
    with st.container(horizontal=True, gap='small'):
        st.download_button('결과 CSV', pd.DataFrame(review_export(rows, review)).to_csv(index=False).encode('utf-8-sig'),
                           file_name='contig_prediction.csv', mime='text/csv', key='result_download', on_click='ignore')
        st.download_button('비교 기록 JSON', json.dumps(snapshot, ensure_ascii=False, indent=2).encode('utf-8'),
                           file_name='contig_review_record.json', mime='application/json', key='review_download', on_click='ignore')


def main():
    st.set_page_config(page_title="Contig Simulator", page_icon="🧬", layout="wide")
    st.html(APP_STYLE)
    st.title('Contig Simulator')
    st.caption('F/R AB1로 조건별 Contig 연결 가능성과 재반응 검토 방향을 확인합니다.')
    left, right = st.columns(2)
    with left:
        f_upload = st.file_uploader('F 방향 AB1', type=['ab1'], key='forward_file')
    with right:
        r_upload = st.file_uploader('R 방향 AB1', type=['ab1'], key='reverse_file')
    ready = f_upload is not None and r_upload is not None
    upload_bytes = [f_upload.getvalue(), r_upload.getvalue()] if ready else []
    fingerprint = sha256(json.dumps({
        "version": APP_VERSION, "hashes": [sha256(data) for data in upload_bytes],
        "names": [f_upload.name, r_upload.name] if ready else [],
    }, sort_keys=True).encode())
    result_key = 'ab1_comparison'
    with st.container(horizontal=True, vertical_alignment='center', gap='medium'):
        clicked = st.button('7개 조건 분석', type='primary', disabled=not ready, key='analyze_button')
        st.caption('작업 시작 기준: 16S는 16 · 18S·26S·ITS는 20')
    if clicked:
        st.session_state.pop(result_key, None)
        try:
            with st.spinner('7개 조건의 Contig 연결 가능성을 분석하고 있습니다…'):
                reads = (read_ab1(upload_bytes[0], f_upload.name, "F"),
                         read_ab1(upload_bytes[1], r_upload.name, "R"))
                rows = analyze_reads(reads)
                st.session_state[result_key] = (fingerprint, reads, rows)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    result = st.session_state.get(result_key)
    if result:
        saved_fingerprint, reads, rows = result
        if saved_fingerprint != fingerprint:
            st.info("파일이 변경되었습니다. Contig 분석을 다시 실행해 주세요.")
            return
        render_result(rows, reads)
    st.caption(f'{APP_VERSION} · 실제 조립 결과와 최종 품질은 별도로 확인해 주세요.')


if __name__ == "__main__":
    main()
