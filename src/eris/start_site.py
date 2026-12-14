"""
What a gene's sequence says about its start codon, for the open-frame rule (#126, ADR 0010): how far its frame runs open
back from the start, and whether a Shine-Dalgarno motif marks the start as real.
"""
from eris.constants import Strand
from eris.relation import StartSite


# Constants ------------------------------------------------------------------------------------------------------------
_STOPS = frozenset({b"TAA", b"TAG", b"TGA"})
# Strong Shine-Dalgarno motifs, matched exactly (ADR 0010)
_SHINE_DALGARNO = (b"GGAG", b"GAGG", b"AGGA", b"AGGAG", b"GGAGG", b"AGGAGG")
_SPACERS = range(5, 11)  # bp between a motif's last base and the start codon
_WINDOW = max(map(len, _SHINE_DALGARNO)) + _SPACERS[-1]  # bp before the start a motif can lie in
_COMPLEMENT = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")


# Functions ------------------------------------------------------------------------------------------------------------
def read_start_site(sequence: bytes, start: int, end: int, strand: Strand) -> StartSite:
    """
    The start site of a gene from `start` to `end` on a contig with this `sequence`, read on the gene's strand: a
    REVERSE gene starts at `end`.

    Its open reach runs back from the start codon to the first in-frame stop codon, short of the stop's last two bases:
    a target end lying there leaves only part of the stop between it and the start. With no stop, it runs back to the
    contig end.
    """
    if strand == Strand.REVERSE:
        before = _reverse_complement(sequence[end:end + _WINDOW])
        reach = len(sequence) - end
        for codon_end in range(end + 3, len(sequence) + 1, 3):
            if _reverse_complement(sequence[codon_end - 3:codon_end]).upper() in _STOPS:
                reach = codon_end - end - 1
                break
    else:
        before = sequence[max(0, start - _WINDOW):start]
        reach = start
        for codon_start in range(start - 3, -1, -3):
            if sequence[codon_start:codon_start + 3].upper() in _STOPS:
                reach = start - codon_start - 1
                break
    return StartSite(reach, _has_shine_dalgarno(before.upper()))


def _has_shine_dalgarno(before: bytes) -> bool:
    """Whether a strong Shine-Dalgarno motif ends 5-10 bp before the end of `before`, the bases before a start codon."""
    n = len(before)
    return any(n - spacer - len(motif) >= 0 and before[n - spacer - len(motif):n - spacer] == motif
               for motif in _SHINE_DALGARNO for spacer in _SPACERS)


def _reverse_complement(sequence: bytes) -> bytes:
    """`sequence` read on its other strand."""
    return sequence.translate(_COMPLEMENT)[::-1]
