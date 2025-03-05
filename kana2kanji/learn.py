import sys
sys.path.append('..')
from __learn__ import *
from __init_var__ import *
from transformers import T5Config

class LMDataCollator:
  def __init__(self, tokenizer, prob_target:float, begin_str:str='', end_str:str=''):
    self.tokenizer = tokenizer
    self.prob_target = prob_target
    self.begin_str = begin_str
    self.end_str = end_str

  def __call__(self, examples):
    input, output = [], []
    prob_target, begin, end, tokenizer = self.prob_target, self.begin_str, self.end_str, self.tokenizer
    if prob_target:
      for x in examples:
        input_ids, labels = x['input_ids'], x['labels']
        flgs = np.nonzero(np.random.rand(len(labels)) < prob_target)[0]
        for i, j in enumerate(flgs):
          if i and flgs[i - 1] == j - 1:
            input_ids[j - 1] = input_ids[j - 1][: -len(end)]
            input_ids[j] = labels[j] + end
          else:
            input_ids[j] = begin + labels[j] + end  
    ret = tokenizer(input, padding=True, return_tensors='pt')
    ret['labels'] = tokenizer(output, padding=True, return_tensors='pt').input_ids
    return ret


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--train_df', required=True, nargs='*', type=str)
    parser.add_argument('--test_df', nargs='*', type=str)
    parser.add_argument('modelname', type=str)
    parser.add_argument('batch_size', type=int)
    parser.add_argument('lr', type=str)
    parser.add_argument('--epoch', type=int, default=1) # epoch to learn. NOT OBJECTED EPOCH!
    parser.add_argument('--init_model', type=str, default='sonoisa/t5-base-japanese-v1.1')
    parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_tsv turn will be randomized with the specified seed at each epoch.')
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--working_dir', type=str, default='working')
    parser.add_argument('--weight_decay', type=float, default=0.1)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--prob_target', type=float, default=0, help='Words of input data will be randomly replaced with target with specified ratio.')
    parser.add_argument('--begin_str', type=str, default='')
    parser.add_argument('--end_str', type=str, default='')
    parser.add_argument('--lr_decay_ratio', type=str, default="1")

    args = parser.parse_args()
    train_df = args.train_df
    test_df = args.test_df
    modelname = args.modelname
    batch_size = args.batch_size
    str_lr = args.lr
    lr = float(str_lr)
    epoch = args.epoch
    init_model = args.init_model
    random_seed = args.random_seed
    device_id = args.device_id
    working_dir = args.working_dir
    weight_decay = args.weight_decay
    fp16 = args.fp16
    bf16 = args.bf16
    tf32 = args.tf32
    torch_compile = args.torch_compile
    prob_target = args.prob_target
    begin_str = args.begin_str
    end_str = args.end_str
    str_lr_decay_ratio = args.lr_decay_ratio
    lr_decay_ratio = float(str_lr_decay_ratio)

    assert train_df
    if not test_df:
      test_df = []
    for tsv in train_df + test_df:
      assert tsv[-4:] == '.pkl'
    assert '/' not in modelname and '\\' not in modelname
    assert batch_size > 0
    assert lr > 0
    assert epoch is not None and epoch >= 0
    assert random_seed is None or random_seed >= 0
    assert device_id is None or device_id >= -1
    assert working_dir
    assert weight_decay is not None and weight_decay >= 0
    assert sum([fp16, bf16, tf32]) <= 1
    assert prob_target is not None and 0 <= prob_target < 1
    assert begin_str is not None and end_str is not None
    assert lr_decay_ratio and 0 < lr_decay_ratio <= 1
    if device_id is not None:
      os.environ['CUDA_VISIBLE_DEVICES'] = str(device_id)
    if tf32:
      torch.backends.cuda.matmul.allow_tf32 = True

    train_dfs = set()
    for df in train_df:
      train_dfs = train_dfs.union(glob.glob(df))
    test_dfs = set()
    for df in test_df:
      test_dfs = test_dfs.union(glob.glob(df))
    train_df, test_df = list(train_dfs), list(test_dfs)
    
    if random_seed is not None:
      random.seed(random_seed)
    
    tokenizer = T5Tokenizer.from_pretrained('sonoisa/t5-base-japanese-v1.1')
    saved_model = glob.glob(f'{working_dir}/{modelname}_*_ep*/')
    if saved_model:
      ep_list = [int(x[:-1].split('_ep')[-1].replace('/', '').replace('\\', '')) for x in saved_model]
      resume_epoch = np.argmax(ep_list)
      saved_model = saved_model[resume_epoch]
      resume_epoch = ep_list[resume_epoch]
      t5 = T5ForConditionalGeneration.from_pretrained(saved_model)
      adamw = AdamW(t5.parameters(),
                    lr = lr * (lr_decay_ratio ** resume_epoch),
                    weight_decay = weight_decay)
      adamw.load_state_dict(torch.load(saved_model + '/optimizer.pt', map_location='cpu'))
    else:
      resume_epoch = 0
      lr_str = str_lr.replace('1e', '') if '1e' in str_lr else str_lr
      if init_model == 'sonoisa/t5-base-japanese-v1.1':
        t5 = T5ForConditionalGeneration.from_pretrained(init_model)
        saved_model = f'{working_dir}/{modelname}_{batch_size}_{lr_str}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_t{prob_target}" if prob_target else ""}_ep0'
      elif init_model == 't5-base':
        t5 = T5ForConditionalGeneration(T5Config.from_pretrained('sonoisa/t5-base-japanese-v1.1'))
        saved_model = f'{working_dir}/{modelname}_wPT_{batch_size}_{lr_str}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_t{prob_target}" if prob_target else ""}_ep0'
      elif init_model == 't5-small':
        t5 = T5ForConditionalGeneration(T5Config.from_pretrained('google-t5/t5-small'))
        saved_model = f'{working_dir}/{modelname}_small_{batch_size}_{lr_str}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_t{prob_target}" if prob_target else ""}_ep0'
      else:
        t5 = T5ForConditionalGeneration.from_pretrained(init_model)
        saved_model = f'{working_dir}/{modelname}_{batch_size}_{lr_str}{f"({str_lr_decay_ratio})" if lr_decay_ratio != 1 else ""}{f"_t{prob_target}" if prob_target else ""}_ep0'
      adamw = AdamW(t5.parameters(),
                    lr = lr,
                    weight_decay = weight_decay)

    epoch = resume_epoch + epoch
    for ep in range(resume_epoch, epoch):
      if random_seed is not None:
        random.shuffle(train_df)

      optim_set_lr(adamw, lr * (lr_decay_ratio ** ep))
      optim_arg = (adamw, get_constant_schedule(adamw))
      for i, df in enumerate(train_df):
        print(f'\nEpoch {ep+1}/{epoch} | Train TSV {i+1}/{len(train_df)}: {df}')

        with open(df, 'rb') as f:
          data = pickle.load(f)
        data = LMDataset(data['input'].values, data['target'].values)
        print(len(data))
        
        train_arg = TrainingArguments(
          output_dir = working_dir,
          do_train = True,
          eval_strategy = 'no',
          per_device_train_batch_size = batch_size,
          learning_rate = lr * (lr_decay_ratio ** ep),
          logging_steps = len(data) // batch_size // 100,
          lr_scheduler_type = 'constant',
          weight_decay = weight_decay,
          num_train_epochs = 1,
          save_strategy = 'no',
          bf16 = bf16,
          fp16 = fp16,
          tf32 = tf32,
          torch_compile = torch_compile,
          report_to = 'none'
        )
        trainer = Trainer(model = t5,
                          args = train_arg,
                          train_dataset = data,
                          tokenizer = tokenizer,
                          optimizers = optim_arg,
                          data_collator = LMDataCollator(tokenizer,
                                                         prob_target,
                                                         begin_str,
                                                         end_str))
        print(trainer.train())

        t5.to('cpu')
        del data, train_arg, trainer
        gc.collect()
        with torch.no_grad():
          torch.cuda.empty_cache()
      
      savepath = saved_model.replace(f'_ep{resume_epoch}', f'_ep{ep+1}')
      t5.save_pretrained(savepath)
      torch.save(adamw.state_dict(), savepath + '/optimizer.pt')

      if not test_df:
        continue

      all_loss, all_steps = 0, 0
      for i, df in enumerate(test_df):
        print(f'\nEpoch {ep+1}/{epoch} | Evaluate TSV {i+1}/{len(test_df)}: {df}')

        with open(df, 'rb') as f:
          data = pickle.load(f)
        data = LMDataset(data['input'].values, data['target'].values)
        
        trainer = Trainer(model = t5,
                          args = TrainingArguments(output_dir = working_dir, per_device_eval_batch_size = batch_size, bf16 = bf16, fp16 = fp16, tf32 = tf32, torch_compile = torch_compile, report_to = 'none'),
                          tokenizer = tokenizer,
                          data_collator = LMDataCollator(tokenizer,
                                                         prob_target,
                                                         begin_str,
                                                         end_str))
        output = trainer.evaluate(eval_dataset = data)
        print(output)
        steps = math.ceil(len(data) / batch_size)
        all_loss += output['eval_loss'] * steps
        all_steps += steps
        with open(f'{working_dir}/loss_history.txt', 'a') as f:
          f.write(f'Epoch {ep+1} {df}: {output["eval_loss"]}\n')

        t5.to('cpu')
        del data, trainer, output
        gc.collect()
        with torch.no_grad():
          torch.cuda.empty_cache()
      
      print(f'grand eval_loss: {all_loss / all_steps}')
      with open(f'{working_dir}/loss_history.txt', 'a') as f:
        f.write(f'Epoch {ep+1} (grand): {all_loss / all_steps}\n')
        

#train loss,test loss|test acc,test cer,test bleu||anthy|crossdomain256+512|livedoor256+512|mC4_310 256+512|medical256+512|open2ch256+512|wikiS240920 256+512 test loss,test acc,test cer,test bleu
#medicalC256               :      0.0760|0.3702 0.9550 0.9267||0.5948 0.9088 0.8721|0.3682 0.9553 0.9272|0.2093 0.9298 0.8949|0.2939 0.8982 0.8552|0.5189 0.9290 0.8947|0.0825 0.8687 0.8033|
# (NO prob_target)         :                                   0.5931 0.9015 0.8716|0.3672 0.9551 0.9269|0.2085 0.9295 0.8945|                    |0.5191 0.9288 0.8945|0.0819 0.8683 0.8027|
#medicalCD256Rwiki_small   :      0.0702|0.4891 0.9613 0.9389||0.6797 0.9487 0.9156|0.4876 0.9614 0.9391|0.3060 0.9492 0.9247|                    |0.6085 0.9493 0.9225|0.1238 0.8967 0.8413|

#open2ch256_small          :      0.0657|0.2769 0.9378 0.9037||0.6544 0.9391 0.9028|0.1604 0.8119 0.7455|0.1976 0.8915 0.8531|0.2595 0.8682 0.8187|0.5348 0.9317 0.8976|0.2769 0.9378 0.9037|
# (NO prob_target)                                             0.6504 0.9388 0.9023|0.1430 0.8114 0.7448|0.1971 0.8911 0.8527|                    |0.5343 0.9315 0.8973|0.2760 0.9376 0.9034|
#                -5        :      0.0734|0.2682 0.9408 0.9055||0.6361 0.9385 0.9007|0.1435 0.8437 0.7804|0.1862 0.9014 0.8604|0.2629 0.8792 0.8305|0.5222 0.9316 0.8946|0.2682 0.9408 0.9055|

#(wiki256_small_64_all_-5) :                                 ||0.6155 0.9233 0.8886|0.3677 0.9429 0.9138|0.3130 0.9526 0.9285|                    |0.5779 0.9415 0.9122|0.1008 0.8844 0.8236|
#(2ch256_small_32_all_-4)  :                                 ||0.6613 0.9363 0.9052|                                                                                   |0.3344 0.9518 0.9225|

