"""V-JEPA 2.0 subpackage.

Contains MLX ports of the V-JEPA **2.0** model building blocks (upstream
``src/models/``).  These differ from the 2.1 modules (in
``vjepa2_core_mlx.models``) — notably ``rotate_queries_or_keys`` is 2-arg here
(no n_registers / has_cls_first) — and are kept in a separate namespace to
avoid any accidental mixing.
"""
