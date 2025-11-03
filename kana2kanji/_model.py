from transformers import (
    AutoConfig,
    T5ForConditionalGeneration,
    T5Tokenizer, 
)



def load_model(model_id: str,
               tokenizer_dict: dict = dict(),
               local_files_only: bool = False,
               tokenizer_local_files_only: bool = None) -> tuple: #model, tokenizer
    assert model_id
    assert tokenizer_dict is not None

    config = AutoConfig.from_pretrained(model_id,
                                        local_files_only = local_files_only).architectures[0]
    if config == 'T5ForConditionalGeneration':
        model = T5ForConditionalGeneration.from_pretrained(model_id,
                                                           local_files_only = local_files_only)
        
        tokenizer_id = 'sonoisa/t5-base-japanese-v1.1'
        if tokenizer_id in tokenizer_dict:
            tokenizer = tokenizer_dict[tokenizer_id]
        else:
            tokenizer = T5Tokenizer.from_pretrained(tokenizer_id,
                                                    local_files_only = local_files_only if tokenizer_local_files_only is None else tokenizer_local_files_only)
            tokenizer_dict[tokenizer_id] = tokenizer
    else:
        raise NotImplementedError(f'Unsupported architecture: {config}')
    
    return model, tokenizer