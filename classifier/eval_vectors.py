from argparse import ArgumentParser
from .create_vectors import (
    _create_dataloader,
    _infer_and_get_vectors,
    _prepare_for_classify,
    VECTOR_ELEMENTS,
)
import torch
from tqdm import tqdm



DEFAULT_MODEL_ID = 'tohoku-nlp/bert-base-japanese-v3'



class SimilarityFunction:
    def __init__(self,
                 description: str = '') -> None:
        assert description is not None

        self.description = description


    def __call__(self,
                 vectors: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
    


class Similarity_Vectors(SimilarityFunction):
    def __init__(self,
                 vectors: torch.Tensor,
                 description: str = '') -> None:
        super().__init__(description = description)

        assert vectors.ndim == 2

        self.vectors_t = vectors.T
        self.vectors_norm_t = torch.linalg.norm(vectors,
                                                dim = 1).reshape(1, -1)


    def __call__(self,
                 vectors: torch.Tensor) -> torch.Tensor:
        product = torch.matmul(vectors, self.vectors_t)

        vectors_norm = torch.linalg.norm(vectors,
                                         dim = 1).reshape(-1, 1)
        norms = torch.matmul(vectors_norm, self.vectors_norm_t)

        matrix = product / norms
        scores = matrix.max(dim = 1).values
        return scores
    


class Similarity_MeanVector(SimilarityFunction):
    def __init__(self,
                 mean_vector: torch.Tensor,
                 description: str = '') -> None:
        super().__init__(description = description)

        assert mean_vector.ndim == 1

        self.mean_vector_t = mean_vector.reshape(-1, 1)
        self.mean_vector_norm = torch.linalg.norm(mean_vector)


    def __call__(self,
                 vectors: torch.Tensor) -> torch.Tensor:
        product = torch.matmul(vectors, self.mean_vector_t).squeeze(1)

        vectors_norm = torch.linalg.norm(vectors,
                                         dim = 1)
        norms = vectors_norm * self.mean_vector_norm

        scores = product / norms
        return scores



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('path', type=str)
    parser.add_argument('df', nargs='+', type=str)
    parser.add_argument('--model', '-m', type=str, default=DEFAULT_MODEL_ID)
    #parser.add_argument('--prob_cut', type=float, default=0, help='When not 0, some samples will be cut to learn simultaneous convertion.')
    #parser.add_argument('--prob_target', type=float, default=0, help='When not 0, some samples will be used for context learning.')
    parser.add_argument('--batch_size', '-b', type=int, default=1)
    parser.add_argument('--device_id', type=int, default=None)
    parser.add_argument('--local_only', action='store_true')
    #parser.add_argument('--random_seed', type=int, default=None, help='If specified, train_df files will be randomized with the specified seed at each epoch.')
    parser.add_argument('--type', '-t', nargs='+', type=str, choices=VECTOR_ELEMENTS, default=['mean_vector'])

    args = parser.parse_args()
    vectorpath = args.path
    df = args.df
    model_id = args.model
    #prob_cut = args.prob_cut
    #prob_target = args.prob_target
    batch_size = args.batch_size
    device_id = args.device_id
    local_only = bool(args.local_only)
    #random_seed = args.random_seed
    eval_type = args.type

    assert vectorpath.endswith('.pt')
    #assert 0 <= prob_cut <= 1
    #assert 0 <= prob_target <= 1
    assert batch_size > 0
    assert device_id is None or device_id >= -1
    #assert random_seed is None or random_seed >= 0
    assert len(eval_type) == len(set(eval_type)), f'Duplicate "eval_type" found. Check args and try again: {eval_type}'

    #load vector file
    vector_dict = torch.load(vectorpath,
                             map_location = 'cpu')
    model_id = vector_dict.get('model_id', None)
    if not model_id:
        model_id = input(f'No "model_id" found in the vector file. Type it. (default: {DEFAULT_MODEL_ID})\n> ').strip()
        if not model_id:
            model_id = DEFAULT_MODEL_ID

    methods = dict()
    if 'mean_vector' in eval_type:
        key = 'mean_vector'
        assert key in vector_dict, f'"{key}" not found in the vector file.'
        methods['mean_vector'] = Similarity_MeanVector(mean_vector = vector_dict[key],
                                                       description = 'cos-similarity with mean vector')
    print(f'Methods which will be used: {eval_type}')
    
    #load model and tokenizer
    paths, model, device = _prepare_for_classify(df = df,
                                                 model_id = model_id,
                                                 device_id = device_id,
                                                 local_only = local_only)

    length = len(paths)
    for i, path in enumerate(paths):
        print(f'\n{i + 1}/{length}: {path}')

        dataloader = _create_dataloader(paths = [path],
                                        #prob_cut = prob_cut,
                                        #prob_target = prob_target,
                                        batch_size = batch_size)

        all_scores = {method: torch.empty(0,
                                          dtype = float) for method in eval_type}
        with torch.no_grad():
            if isinstance(model, tuple):
                model_, tokenizer = model
                for inputs in tqdm(dataloader):
                    encoding = tokenizer(inputs,
                                         padding = True,
                                         return_tensors = 'pt')
                    vectors = _infer_and_get_vectors(encoding = encoding,
                                                     model = model_,
                                                     device = device)['vectors']
                    vectors = torch.stack(vectors)

                    for method, sim_class in methods.items():
                        scores = sim_class(vectors = vectors)
                        all_scores[method] = torch.cat((all_scores[method], scores),
                                                       0)
            else: #SentenceTransformer
                for inputs in tqdm(dataloader):
                    vectors = model.encode(inputs,
                                           convert_to_tensor = True).to('cpu')

                    for method, sim_class in methods.items():
                        scores = sim_class(vectors = vectors)
                        all_scores[method] = torch.cat((all_scores[method], scores),
                                                       0)

        for method, sim_class in methods.items():
            print(f'{sim_class.description}: {all_scores[method].mean().item()}')