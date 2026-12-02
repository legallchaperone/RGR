"""Differentiable soft-quadmask composition."""
from __future__ import annotations

_L_PRIMARY = 0.0
_L_OVERLAP = 63.0 / 255.0
_L_AFFECTED = 127.0 / 255.0
_L_BACKGROUND = 1.0


def soft_quadmask(m_dir, m_ind):
    """Soft grayscale quadmask in [0,1]: 0≈primary … 1≈background."""
    p_primary = m_dir * (1 - m_ind)
    p_overlap = m_dir * m_ind
    p_affected = (1 - m_dir) * m_ind
    p_background = (1 - m_dir) * (1 - m_ind)
    return (_L_PRIMARY * p_primary
            + _L_OVERLAP * p_overlap
            + _L_AFFECTED * p_affected
            + _L_BACKGROUND * p_background)


def to_void_vae_input(g):
    """VOID pipeline-entry convention (remove≈1, keep≈0); not for the VAE-direct path."""
    return 1.0 - g


_AFFECTED_POST = 128.0 / 255.0


def soft_quadmask_trainer(m_dir, m_ind):
    """Soft grayscale fed straight to the VAE: remove=0, affected=128/255, keep=1."""
    p_remove = m_dir                        # m_dir covers primary ∪ overlap
    p_affected = (1 - m_dir) * m_ind
    p_keep = (1 - m_dir) * (1 - m_ind)
    return _AFFECTED_POST * p_affected + 1.0 * p_keep
