from collections import defaultdict
from learn import *


if __name__ == '__main__':    
    parser = ArgumentParser()
    parser.add_argument('--model', required=True, nargs='+', type=str)
    parser.add_argument('--df', required=True, nargs='+', type=str)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch. When -1, random seed will be used.')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--working_dir', type=str, default='working')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut for simultaneous convert learning')
    parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    
    args = parser.parse_args()
    model_ids = args.model
    test_df = args.df
    batch_size = args.batch_size
    random_seed = args.random_seed
    device_id = args.device_id
    working_dir = args.working_dir
    fp16 = args.fp16
    bf16 = args.bf16
    tf32 = args.tf32
    torch_compile = args.torch_compile
    prob_cut = args.prob_cut
    prob_target = args.prob_target
    
    assert batch_size > 0
    assert random_seed is None or random_seed >= -1
    assert device_id is None or device_id >= -1
    assert working_dir
    assert sum([fp16, bf16]) <= 1
    assert prob_cut is not None and 0 <= prob_cut <= 1
    assert prob_target is not None and 0 <= prob_target <= 1
    if device_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    
    #get test file path
    test_dfs = []
    for df in test_df:
        new = glob_with_sorted_num(df)
        assert new, f'No file found for test: {df}'
        test_dfs += new
    assert len(test_dfs) == len(set(test_dfs)), 'duplicate file found for df'
    print(test_dfs)

    #define random seed for each epoch
    if random_seed is not None:
        torch.backends.cudnn.benchmark = False
        if random_seed == -1:
            random_seed = torch.randint(1000000,
                                        (1, )).item()
            print(f'randomly selected seed: {random_seed}')

    #get all model dir_s
    models = []
    tokenizer_dict = defaultdict(lambda: dict())
    for model_id in model_ids:
        ids = glob.glob(model_id)
        assert ids, f'No model found: {model_id}'
        for id in ids:
            config = AutoConfig.from_pretrained(id).architectures[0]
            if config == 'T5ForConditionalGeneration':
                tokenizer_name, dic = 'sonoisa/t5-base-japanese-v1.1', tokenizer_dict[config]
                if tokenizer_name not in dic:
                    dic[tokenizer_name] = T5Tokenizer.from_pretrained(tokenizer_name)

                model = T5ForConditionalGeneration.from_pretrained(id)

                models.append((id, dic[tokenizer_name], model))
            else:
                raise ValueError(f'model architecture invalid: {config}')
    print([x[0] for x in models])
    
    #eval each model
    rng = torch.Generator()
    length_model, length_df = len(models), len(test_dfs)
    for i, (id, tokenizer, model) in enumerate(models):
        print(f'\n\n[Model {i + 1}/{len(models)}] {id}',
              end = '')
        if random_seed is not None:
            rng.manual_seed(random_seed)
        all_loss, all_steps = 0, 0
        for j, df in enumerate(test_dfs):
            print(f'\nModel {i + 1}/{length_model} Evaluate {j + 1}/{length_df}: {df}')
            with open(df, 'rb') as f:
                data = pickle.load(f)
            if not prob_cut and not prob_target:
                data = data.map(lambda x: ''.join(x))
            data = LMDataset(data['input'].values.tolist(),
                             data['target'].values.tolist())
            length = len(data)
            print(length)
            
            trainer = Trainer(
                model = model,
                args = TrainingArguments(
                    output_dir = working_dir,
                    per_device_eval_batch_size = batch_size,
                    fp16 = fp16,
                    bf16 = bf16,
                    tf32 = tf32,
                    torch_compile = torch_compile,
                    report_to = 'none',
                    seed = random_seed if random_seed is not None else 42
                ),
                data_collator = LMDataCollator(tokenizer,
                                               prob_cut,
                                               prob_target,
                                               rng)
            )
            output = trainer.evaluate(eval_dataset = data)
            print(output)

            #steps = math.ceil(length / batch_size)
            loss = output['eval_loss']
            all_loss += loss * length #steps #
            all_steps += length #steps #
            print(f'loss: {loss}')

            del data, trainer
        
        print(f'\ngrand eval_loss: {all_loss / all_steps}')