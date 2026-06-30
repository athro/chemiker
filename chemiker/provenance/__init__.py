"""
Data-provenance subsystem: persistent seen-sets for novelty computation.

    from chemiker.provenance import SeenSet
    seen = SeenSet(key='inchikey')          # backend auto-selected
    seen.add_many(corpus_smiles)
    seen.save('corpus.seen.pkl')
    is_known = 'CCO' in seen
"""

from chemiker.provenance.seen_set import SeenSet

__all__ = ['SeenSet']
