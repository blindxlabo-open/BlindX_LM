from create_vectors import *
from torch.distributions.multivariate_normal import MultivariateNormal
#from scipy.stats import multivariate_normal


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('df', nargs='+', type=str)
    parser.add_argument('--vector', '-v', type=str, required=True)
    parser.add_argument('--model', type=str, default='tohoku-nlp/bert-base-japanese-v3')
    parser.add_argument('--batch_size', '-b', type=int, default=1)
    parser.add_argument('--device_id', type=int, default=None)
    #parser.add_argument('--torch_compile', action='store_true')
    parser.add_argument('--local_only', action='store_true')
    parser.add_argument('--max_length', type=int, default=256)
    parser.add_argument('--method', '-m', nargs='+', type=str, choices=['all_vectors', 'mean_vector', 'pdf'], default=None)
    #parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut for simultaneous convert learning')
    #parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')

    args = parser.parse_args()
    test_df = args.df
    vectorfile = args.vector
    modelname = args.model
    batch_size = args.batch_size
    device_id = args.device_id
    #torch_compile = args.torch_compile
    local_only = bool(args.local_only)
    max_length = args.max_length
    method = args.method
    #prob_cut = args.prob_cut
    #prob_target = args.prob_target

    assert vectorfile and vectorfile.endswith('.pt')
    assert batch_size > 0
    assert device_id is None or device_id >= -1
    assert max_length > 0 or max_length == -1
    assert method is None or len(method) == len(set(method))
    #assert prob_cut is not None and 0 <= prob_cut <= 1
    #assert prob_target is not None and 0 <= prob_target <= 1
    if device_id is not None:
        device = f'cuda:{device_id}' if device_id != -1 else 'cpu'
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    #get file path
    test_dfs = []
    for df in test_df:
        new = glob_with_sorted_num(df)
        assert new, f'No file found for train: {df}'
        test_dfs += new
    length_df = len(test_dfs)
    assert length_df == len(set(test_dfs)), 'duplicate test file found'
    print(test_dfs)

    #load model
    if modelname == 'tohoku-nlp/bert-base-japanese-v3':
        tokenizer = BertJapaneseTokenizer.from_pretrained(modelname,
                                                          local_files_only = local_only)
        model = BertModel.from_pretrained(modelname,
                                          local_files_only = local_only)
    elif modelname == 'bert-base-japanese-char-v3':
        tokenizer = BertJapaneseTokenizer.from_pretrained(modelname,
                                                          local_files_only = local_only)
        model = BertModel.from_pretrained(modelname,
                                          local_files_only = local_only)
    else:
        raise NotImplementedError(f'Not implemented model: {modelname}')
    
    if max_length != -1:
        assert max_length <= tokenizer.model_max_length
    else:
        #max_length_list.append(tokenizer.model_max_length)
        max_length = tokenizer.model_max_length

    #torch.compile
    classifier_initialize(model, tokenizer, device)

    #load vector file
    vector_dict = torch.load(vectorfile,
                             map_location = 'cpu')
    all_vectors, mean_vector, covariance = vector_dict.get('vectors', None), vector_dict.get('mean_vector', None), vector_dict.get('covariance', None)
    available_all_vectors_similarity, available_mean_vector_similarity = all_vectors is not None and 'all_vectors' in method, mean_vector is not None and 'mean_vector' in method
    available_pdf = available_mean_vector_similarity and covariance is not None and 'pdf' in method
    availables = []
    if available_all_vectors_similarity:
        availables.append('cos-similarity with mean of all vectors')
        all_vectors_t = all_vectors.T
        all_vectors_norm_t = torch.linalg.norm(all_vectors,
                                               dim = 1).reshape(1, -1)
    if available_mean_vector_similarity:
        availables.append('cos-similarity with mean vector')
        mean_vector_t = mean_vector.reshape(-1, 1)
        mean_vector_norm = torch.linalg.norm(mean_vector)
    if available_pdf:
        availables.append('PDF mean of multivariate normal dist')
        mn = MultivariateNormal(mean_vector, covariance)
        #mn = multivariate_normal(mean = mean_vector.numpy(),
        #                         cov = covariance.numpy())
    
    print(f'Available methods: {availables}')
    
    for i, df in enumerate(test_dfs):
        print(f'\n{i + 1}/{length_df}: {df}')
        with open(df, 'rb') as f:
            data = pickle.load(f)
        if False: #prob_cut or prob_target:
            assert isinstance(data['target'][0], list)
            targets = data['target'].values.tolist()
        else:
            data = data.drop(columns = 'target')
            if isinstance(data['input'][0], list):
                data = data.map(lambda x: ''.join(x))
            targets = None
        inputs = data['input'].values.tolist()
        del data    
        data = LMDataset(inputs, targets, not targets)
        del inputs, targets
        print(len(data))

        dataloader = DataLoader(data,
                                shuffle = False,
                                batch_size = batch_size,
                                collate_fn = LMCLDataCollator(tokenizer,))
                                                              #prob_cut,
                                                              #prob_target,
                                                              #rng))

        all_scores = torch.empty(0,
                                 dtype = float)
        all_mean_scores = torch.empty(0,
                                      dtype = float)
        all_pdfs = torch.empty(0,
                               dtype = float)
        with torch.no_grad():
            for encoding in tqdm(dataloader):
                encoding = {k: v.to(device) for k, v in encoding.items()}
                output = model(**encoding)

                vectors = []
                for attention_mask, last_hidden_state in zip(encoding['attention_mask'], output.last_hidden_state):
                    token_emb = last_hidden_state[ : attention_mask.sum()].mean(0).to('cpu')
                    vectors.append(token_emb)
                vectors = torch.stack(vectors)

                vectors_norm = torch.linalg.norm(vectors,
                                                 dim = 1).reshape(-1, 1)

                if available_all_vectors_similarity:
                    product = torch.matmul(vectors, all_vectors_t)
                    norms = torch.matmul(vectors_norm, all_vectors_norm_t)
                    matrix = product / norms
                    scores = matrix.max(dim = 1).values
                    all_scores = torch.cat((all_scores, scores),
                                           0)
                
                if available_mean_vector_similarity:
                    product = torch.matmul(vectors, mean_vector_t).squeeze(1)
                    norms = vectors_norm.squeeze(1) * mean_vector_norm
                    matrix = product / norms
                    all_mean_scores = torch.cat((all_mean_scores, matrix),
                                                0)
                    
                if available_pdf:
                    pdfs = torch.exp(mn.log_prob(vectors))
                    all_pdfs = torch.cat((all_pdfs, pdfs),
                                         0)
                
        if available_all_vectors_similarity:
            print(f'cos-similarity with mean of all vectors: {all_scores.mean().item()}')
        if available_mean_vector_similarity:
            print(f'cos-similarity with mean vector: {all_mean_scores.mean().item()}')
        if available_pdf:
            print(f'PDF mean of multivariate normal dist: {all_pdfs.mean().item()}')