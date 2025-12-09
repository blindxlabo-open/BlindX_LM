from torch.cuda import is_available



def get_auto_device() -> str:
    return 'cuda' if is_available() else 'cpu'



def device_id_to_device(device_id: int) -> str:
    assert device_id is None or device_id >= -1

    if device_id is not None:
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'
    else:
        device = get_auto_device()
    
    return device



def device_None_process(device: str) -> str:
    if device is None:
        device = get_auto_device()
    
    return device