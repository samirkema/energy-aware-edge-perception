"""Read-only numerical diagnostics; no relaxed acceptance thresholds."""
from contextlib import ExitStack, contextmanager
import numpy as np
from f2g_radio_trt import replace_method


def pose_differences(reference, candidate):
    from scipy.spatial.transform import Rotation
    a, b = reference['pred_affine'], candidate['pred_affine']
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (4, 4):
        raise ValueError('Expected matched Nx4x4 poses')
    if reference['pred_size'].shape != candidate['pred_size'].shape or reference['pred_size'].shape != (len(a), 3):
        raise ValueError('Expected matched Nx3 sizes')
    if not all(np.isfinite(v).all() for v in (a, b, reference['pred_size'], candidate['pred_size'])):
        raise ValueError('Nonfinite pose/size')
    degrees = np.rad2deg(Rotation.from_matrix(b[:, :3, :3] @ a[:, :3, :3].transpose(0, 2, 1)).magnitude())
    translation = np.linalg.norm(b[:, :3, 3] - a[:, :3, 3], axis=1) * 1000
    size = np.max(np.abs(candidate['pred_size'] - reference['pred_size']), axis=1) * 1000
    return dict(rotation_degrees=degrees.tolist(), translation_mm=translation.tolist(), size_max_axis_mm=size.tolist())


def compare_traces(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('Captured stage names differ')
    stages, routes = {}, {}
    for name, a in reference.items():
        b = candidate[name]
        if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Invalid captured stage: ' + name)
        delta = b.astype(np.float64) - a.astype(np.float64)
        stages[name] = dict(max_abs=float(np.max(np.abs(delta))),
                            relative_l2=float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(a.ravel()), 1e-30)),
                            strict_passed=bool(np.allclose(a, b, rtol=1e-4, atol=1e-5)))
        if name.endswith('/routes'):
            changed = np.any(np.sort(a, axis=-1) != np.sort(b, axis=-1), axis=-1)
            gap_name = name.removesuffix('/routes') + '/boundary_gap'
            routes[name] = dict(changed_tokens=int(changed.sum()),
                                token_indices=np.flatnonzero(changed.ravel()).tolist(),
                                original_min_boundary_gap=float(reference[gap_name].min()),
                                candidate_min_boundary_gap=float(candidate[gap_name].min()),
                                original_changed_token_gaps=reference[gap_name][changed].tolist(),
                                candidate_changed_token_gaps=candidate[gap_name][changed].tolist())
    return dict(stages=stages, routing=routes,
                note='Stage errors and routing changes are diagnostics, not accuracy or timing acceptance gates.')


@contextmanager
def capture_stages(model, moe_modules, target_position, batch_size, torch):
    """Observe one object's stages and expert choices without replacing the math."""
    arrays = {}
    def save(name, value):
        if torch.is_tensor(value):
            if value.ndim == 0 or value.shape[0] != batch_size:
                raise ValueError('Unexpected stage batch axis: ' + name)
            if name in arrays:
                raise ValueError('Stage executed twice: ' + name)
            arrays[name] = value[target_position:target_position+1].detach().cpu().numpy().copy()
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                if item is not None:
                    save(f'{name}/{i}', item)
    names = ['base_model.radio_fusion_net', 'base_model.grouper', 'base_model.pos_embed',
             'base_model.input_proj', 'base_model.feature_fusion', 'base_model.increase_dim',
             'rotat_head', 'trans_head', 'size_head']
    modules = dict(model.named_modules())
    with ExitStack() as stack:
        radio = model.base_model.radio_encoder
        forward = radio.forward_intermediates
        def radio_forward(*args, **kwargs):
            result = forward(*args, **kwargs)
            features = result if kwargs.get('intermediates_only') else result[1]
            save('radio', features)
            return result
        stack.enter_context(replace_method(radio, 'forward_intermediates', radio_forward))
        for name in names:
            def output_hook(_module, _inputs, value, key=name): save(key, value)
            handle = modules[name].register_forward_hook(output_hook)
            stack.callback(handle.remove)
        for short_name, module in moe_modules:
            name = 'moe/' + short_name
            def input_hook(_module, inputs, key=name): save(key + '/input', inputs[0])
            def output_hook(_module, _inputs, value, key=name): save(key + '/output', value)
            def gate_hook(_module, _inputs, scores, key=name, k=module.top_k):
                save(key + '/gate_scores', scores)
                probabilities = torch.softmax(scores, dim=-1)
                # Same top-k call as the model; a separate k+1 query measures
                # the boundary margin without substituting its selected indices.
                _, indices = torch.topk(probabilities, k, dim=-1)
                boundary, _ = torch.topk(probabilities, k + 1, dim=-1)
                save(key + '/routes', indices)
                save(key + '/boundary_gap', boundary[..., k-1] - boundary[..., k])
            if module.top_k >= module.num_experts:
                raise ValueError('Routing diagnostic needs at least one unselected expert')
            for handle in (module.register_forward_pre_hook(input_hook), module.register_forward_hook(output_hook),
                           module.gate.register_forward_hook(gate_hook)):
                stack.callback(handle.remove)
        yield arrays
