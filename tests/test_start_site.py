import pytest

from eris.constants import Strand
from eris.relation import StartSite
from eris.start_site import read_start_site

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def _both_strands(sequence: str, start: int, end: int):
    """The forward gene from `start` to `end`, then the same gene on the other strand of the reverse complement."""
    n = len(sequence)
    return [(sequence.encode(), start, end, Strand.FORWARD),
            (sequence.translate(_COMPLEMENT)[::-1].encode(), n - end, n - start, Strand.REVERSE)]


GENE = "ATGCCCCCCCCCTAA"  # 15 bp


@pytest.mark.parametrize("upstream, open_reach", [
    # An in-frame stop 12 bp back: a target end up to 11 bp back leaves only part of it between, which is ignored
    ("TAA" + "CCC" * 3, 11),
    ("TGA" + "CCC" * 3, 11),
    ("TAG" + "CCC", 5),
    ("TAG", 2),  # right before the start
    # No in-frame stop: open back to the contig end
    ("CCC" * 3, 9),
    ("CCCCC", 5),
    # A stop out of frame does not close it
    ("CTAACC", 6),
    ("taaccc", 5),  # soft-masked
])
def test_a_genes_frame_runs_open_back_from_its_start_to_the_first_in_frame_stop(upstream, open_reach):
    for sequence, start, end, strand in _both_strands(upstream + GENE, len(upstream), len(upstream) + len(GENE)):
        assert read_start_site(sequence, start, end, strand).open_reach == open_reach, strand


@pytest.mark.parametrize("motif, spacer, expected", [
    *((m, sp, e) for m in ("GGAG", "GAGG", "AGGA", "AGGAG", "GGAGG", "AGGAGG", "ggag")
      for sp, e in ((5, True), (10, True), (11, False))),
    *((m, 4, False) for m in ("GGAG", "GAGG", "AGGA")),
    # Ending 4 bp before, a longer motif still holds a 4-mer ending 5 or 6 bp before
    ("AGGAG", 4, True), ("AGGAGG", 4, True),
])
def test_a_strong_shine_dalgarno_motif_ending_5_to_10_bp_before_the_start_marks_it(motif, spacer, expected):
    upstream = "TTTTTTTTTTTT" + motif + "T" * spacer
    for sequence, start, end, strand in _both_strands(upstream + GENE, len(upstream), len(upstream) + len(GENE)):
        assert read_start_site(sequence, start, end, strand).shine_dalgarno is expected, strand


@pytest.mark.parametrize("upstream", ["TTTTTTTTGAGTTTTTTT", "TTTTTAGGTTTTTTT", "TTTTTTTTTTTT", "GGATTTTTTT"])
def test_a_weak_or_missing_motif_does_not_mark_the_start(upstream):
    for sequence, start, end, strand in _both_strands(upstream + GENE, len(upstream), len(upstream) + len(GENE)):
        assert read_start_site(sequence, start, end, strand).shine_dalgarno is False, strand


def test_a_gene_at_the_contig_start_is_open_0_bp_with_no_motif():
    for sequence, start, end, strand in _both_strands(GENE + "CCC", 0, len(GENE)):
        assert read_start_site(sequence, start, end, strand) == StartSite(0, False)
