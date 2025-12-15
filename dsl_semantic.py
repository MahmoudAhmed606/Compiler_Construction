# Simple semantic validation for the DSL AST (ModelNode / LayerNode)

REQUIRED_PARAMS = {
    'Dense': ['units'],
    'Conv2D': ['filters', 'kernel_size'],
    'LSTM': ['units'],
    'GRU': ['units'],
}


def _is_int_like(v):
    return isinstance(v, int) or (isinstance(v, str) and v.isdigit())


def validate_layer(layer):
    errors = []
    ltype = layer.layer_type
    params = layer.parameters or {}

    # check required params
    if ltype in REQUIRED_PARAMS:
        for p in REQUIRED_PARAMS[ltype]:
            if p not in params:
                errors.append(f"Layer {ltype} missing required parameter '{p}'")

    # basic type checks (extend as needed)
    if 'units' in params:
        u = params['units']
        if not _is_int_like(u):
            errors.append(f"Layer {ltype} param 'units' must be an integer, got {u!r}")

    if 'kernel_size' in params:
        ks = params['kernel_size']
        if not (isinstance(ks, int) or isinstance(ks, list) or isinstance(ks, tuple)):
            errors.append(f"Layer {ltype} param 'kernel_size' must be int or list/tuple, got {ks!r}")

    # you can add more rules: allowed activations, rate in [0,1], etc.

    return errors


def validate_model(model_node):
    """
    Returns (is_ok: bool, errors: list[str])
    """
    errors = []
    if not hasattr(model_node, 'layers'):
        return False, ["AST has no attribute 'layers'"]

    if len(model_node.layers) == 0:
        errors.append("Model has no layers")

    for idx, layer in enumerate(model_node.layers):
        layer_errs = validate_layer(layer)
        for e in layer_errs:
            errors.append(f"Layer #{idx+1}: {e}")

    # validate compile_config keys if desired
    cc = getattr(model_node, 'compile_config', None)
    if cc is None:
        errors.append("No compile configuration found (using defaults is possible)")

    return (len(errors) == 0), errors
