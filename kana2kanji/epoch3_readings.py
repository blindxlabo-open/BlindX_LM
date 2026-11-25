"""Apply verified reading changes to one in-memory training shard."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def apply_reading_patch(data, file_handle, archive_path):
    name = Path(file_handle.name).name
    with ZipFile(archive_path) as archive:
        record = json.loads(archive.read(name + '.json'))
    file_handle.seek(0)
    if hashlib.file_digest(file_handle, 'sha256').hexdigest() != record['sha256']:
        raise ValueError(f'Reading patch does not match {name}')
    if len(data['target']) != record['rows']:
        raise ValueError(f'Row count mismatch in {name}')
    for index, old, new in record['edits']:
        if data['input'][index] != old:
            raise ValueError(f'Unexpected reading at {name}:{index}')
        context = data['context_input'][index]
        if context is not None:
            suffix = '<extra_id_0>' + old + '<extra_id_1>'
            if not context.endswith(suffix):
                raise ValueError(f'Unexpected context at {name}:{index}')
            data['context_input'][index] = context[:-len(suffix)] + '<extra_id_0>' + new + '<extra_id_1>'
        data['input'][index] = new


def check_series_patch(marker, patch, resume_epoch, resume_split):
    if patch:
        with patch.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
    else:
        digest = None
    if marker.exists():
        if marker.read_text(encoding='ascii').strip() != digest:
            raise ValueError('Resume this series with the original epoch-3 reading patch')
    elif patch and (resume_epoch > 2 or (resume_epoch == 2 and resume_split)):
        raise ValueError('Epoch 3 already started without this patch. Resume separately from epoch 2.')
    return digest
