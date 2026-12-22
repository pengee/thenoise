"""Direct3D-V3 (latent-free sparse-voxel diffusion) port.

Stages the ``SparseDiT`` cascade, its image conditioner and the geometry
utilities, with the CUDA/flash-attention dependencies replaced by portable
PyTorch so the model runs on ROCm (gfx1151). See the milestone plan.
"""
