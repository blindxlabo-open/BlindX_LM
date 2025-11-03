from torch.cuda import is_available



def device_id_to_device(device_id: int) -> str:
    assert device_id is None or device_id >= -1

    if device_id is not None:
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'
    else:
        device = 'cuda' if is_available() else 'cpu'
    
    return device