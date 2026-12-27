import sys
import os
import torch
from math import log
from itertools import chain
from collections import defaultdict, Counter
from multiprocessing import Pool
from functools import partial
from tqdm.auto import tqdm
from torch.nn.utils.rnn import pad_sequence
from distutils.version import LooseVersion

from transformers import BertConfig, XLNetConfig, XLMConfig, RobertaConfig
from transformers import AutoModel, GPT2Tokenizer
from transformers import logging
logging.set_verbosity_error()

from . import __version__
from transformers import __version__ as trans_version
import string

__all__ = []

SCIBERT_URL_DICT = {
    "scibert-scivocab-uncased": "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scibert/pytorch_models/scibert_scivocab_uncased.tar",  # recommend by the SciBERT authors
    "scibert-scivocab-cased": "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scibert/pytorch_models/scibert_scivocab_cased.tar",
    "scibert-basevocab-uncased": "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scibert/pytorch_models/scibert_basevocab_uncased.tar",
    "scibert-basevocab-cased": "https://s3-us-west-2.amazonaws.com/ai2-s2-research/scibert/pytorch_models/scibert_basevocab_cased.tar",
}


lang2model = defaultdict(lambda: "microsoft/codebert-base-mlm")
lang2model.update({
        "python": "neulab/codebert-python",
        "javascript": "neulab/codebert-javascript",
        "js": "neulab/codebert-javascript",
        "c": "neulab/codebert-c",
        "cpp": "neulab/codebert-cpp",
        "c++": "neulab/codebert-cpp",
        "java": "neulab/codebert-java",
})

model2layers = defaultdict(lambda: 10)
model2layers.update({
    "microsoft/codebert-base-mlm": 10,
    "neulab/codebert-python": 11,
    "neulab/codebert-javascript": 10,
    "neulab/codebert-c": 10,
    "neulab/codebert-cpp": 10,
    "neulab/codebert-java": 7,
    # "codebert_c_100k_base": 10,
    # "bert-base-uncased": 9,  # 0.6925188074454226
    # "bert-large-uncased": 18,  # 0.7210358126642836
    # "bert-base-cased-finetuned-mrpc": 9,  # 0.6721947475618048
    # "bert-base-multilingual-cased": 9,  # 0.6680687802637132
    # "bert-base-chinese": 8,
    # "roberta-base": 10,  # 0.706288719158983
    # "roberta-large": 17,  # 0.7385974720781534
    # "roberta-large-mnli": 19,  # 0.7535618640417984
    # "roberta-base-openai-detector": 7,  # 0.7048158349432633
    # "roberta-large-openai-detector": 15,  # 0.7462770207355116
    # "xlnet-base-cased": 5,  # 0.6630103662114238
    # "xlnet-large-cased": 7,  # 0.6598800720297179
    # "xlm-mlm-en-2048": 6,  # 0.651262570131464
    # "xlm-mlm-100-1280": 10,  # 0.6475166424401905
    # "scibert-scivocab-uncased": 8,  # 0.6590354319927313
    # "scibert-scivocab-cased": 9,  # 0.6536375053937445
    # "scibert-basevocab-uncased": 9,  # 0.6748944832703548
    # "scibert-basevocab-cased": 9,  # 0.6524624150542374
    # "distilroberta-base": 5,  # 0.6797558139322964
    # "distilbert-base-uncased": 5,  # 0.6756659152782033
    # "distilbert-base-uncased-distilled-squad": 4,  # 0.6718318036382493
    # "distilbert-base-multilingual-cased": 5,  # 0.6178131050889238
    # "albert-base-v1": 10,  # 0.654237567249745
    # "albert-large-v1": 17,  # 0.6755890754323239
    # "albert-xlarge-v1": 16,  # 0.7031844211905911
    # "albert-xxlarge-v1": 8,  # 0.7508642218461096
    # "albert-base-v2": 9,  # 0.6682455591837927
    # "albert-large-v2": 14,  # 0.7008537594374035
    # "albert-xlarge-v2": 13,  # 0.7317228357869254
    # "albert-xxlarge-v2": 8,  # 0.7505160257184014
    # "xlm-roberta-base": 9,  # 0.6506799445871697
    # "xlm-roberta-large": 17,  # 0.6941551437476826
    # "google/electra-small-generator": 9,  # 0.6659421842117754
    # "google/electra-small-discriminator": 11,  # 0.6534639151385759
    # "google/electra-base-generator": 10,  # 0.6730033453857188
    # "google/electra-base-discriminator": 9,  # 0.7032089590812965
    # "google/electra-large-generator": 18,  # 0.6813370013104459
    # "google/electra-large-discriminator": 14,  # 0.6896675824733477
    # "google/bert_uncased_L-2_H-128_A-2": 1,  # 0.5887998733228855
    # "google/bert_uncased_L-2_H-256_A-4": 1,  # 0.6114863547661203
    # "google/bert_uncased_L-2_H-512_A-8": 1,  # 0.6177345529192847
    # "google/bert_uncased_L-2_H-768_A-12": 2,  # 0.6191261237956839
    # "google/bert_uncased_L-4_H-128_A-2": 3,  # 0.6076202863798991
    # "google/bert_uncased_L-4_H-256_A-4": 3,  # 0.6205239036810148
    # "google/bert_uncased_L-4_H-512_A-8": 3,  # 0.6375351621856903
    # "google/bert_uncased_L-4_H-768_A-12": 3,  # 0.6561849979644787
    # "google/bert_uncased_L-6_H-128_A-2": 5,  # 0.6200458425360283
    # "google/bert_uncased_L-6_H-256_A-4": 5,  # 0.6277501629539081
    # "google/bert_uncased_L-6_H-512_A-8": 5,  # 0.641952305130849
    # "google/bert_uncased_L-6_H-768_A-12": 5,  # 0.6762186226247106
    # "google/bert_uncased_L-8_H-128_A-2": 7,  # 0.6186876506711779
    # "google/bert_uncased_L-8_H-256_A-4": 7,  # 0.6447993208267708
    # "google/bert_uncased_L-8_H-512_A-8": 6,  # 0.6489729408169956
    # "google/bert_uncased_L-8_H-768_A-12": 7,  # 0.6705203359541737
    # "google/bert_uncased_L-10_H-128_A-2": 8,  # 0.6126762064125278
    # "google/bert_uncased_L-10_H-256_A-4": 8,  # 0.6376350032576573
    # "google/bert_uncased_L-10_H-512_A-8": 9,  # 0.6579006292799915
    # "google/bert_uncased_L-10_H-768_A-12": 8,  # 0.6861146692220176
    # "google/bert_uncased_L-12_H-128_A-2": 10,  # 0.6184105693383591
    # "google/bert_uncased_L-12_H-256_A-4": 11,  # 0.6374004994430261
    # "google/bert_uncased_L-12_H-512_A-8": 10,  # 0.65880012149526
    # "google/bert_uncased_L-12_H-768_A-12": 9,  # 0.675911357700092
})


def sent_encode(tokenizer, sent):
    "Encoding as sentence based on the tokenizer"
    sent = sent.strip()
    if sent == "":
        return tokenizer.build_inputs_with_special_tokens([])
    elif isinstance(tokenizer, GPT2Tokenizer):
        # for RoBERTa and GPT-2
        import transformers
        if LooseVersion(transformers.__version__) >= LooseVersion("3.0.0"):
            # Uri: truncation=False
            # return tokenizer.encode(sent, add_special_tokens=True, add_prefix_space=True, max_length=tokenizer.max_len, truncation=True)
            return tokenizer.encode(sent, add_special_tokens=True, add_prefix_space=True, max_length=tokenizer.max_len, truncation='do_not_truncate')
        else:
            return tokenizer.encode(sent, add_special_tokens=True, add_prefix_space=True, max_length=tokenizer.max_len)
    else:
        import transformers
        if LooseVersion(transformers.__version__) >= LooseVersion("3.0.0"):
            # return tokenizer.encode(sent, add_special_tokens=True, max_length=tokenizer.model_max_length, truncation=True)
            # Uri: truncation=False
            return tokenizer.encode(sent, add_special_tokens=True, max_length=tokenizer.model_max_length, truncation='do_not_truncate')
        else:
            return tokenizer.encode(sent, add_special_tokens=True, max_length=tokenizer.model_max_length)


def get_model(model_type, num_layers, all_layers=None):
    if model_type.startswith("scibert"):
        model = AutoModel.from_pretrained(cache_scibert(model_type))
    else:
        model = AutoModel.from_pretrained(model_type)
    model.eval()

    # drop unused layers
    if not all_layers:
        if hasattr(model, "n_layers"):  # xlm
            assert (
                0 <= num_layers <= model.n_layers
            ), f"Invalid num_layers: num_layers should be between 0 and {model.n_layers} for {model_type}"
            model.n_layers = num_layers
        elif hasattr(model, "layer"):  # xlnet
            assert (
                0 <= num_layers <= len(model.layer)
            ), f"Invalid num_layers: num_layers should be between 0 and {len(model.layer)} for {model_type}"
            model.layer = torch.nn.ModuleList([layer for layer in model.layer[:num_layers]])
        elif hasattr(model, "encoder"):  # albert
            if hasattr(model.encoder, "albert_layer_groups"):
                assert (
                    0 <= num_layers <= model.encoder.config.num_hidden_layers
                ), f"Invalid num_layers: num_layers should be between 0 and {model.encoder.config.num_hidden_layers} for {model_type}"
                model.encoder.config.num_hidden_layers = num_layers
            else:  # bert, roberta
                assert (
                    0 <= num_layers <= len(model.encoder.layer)
                ), f"Invalid num_layers: num_layers should be between 0 and {len(model.encoder.layer)} for {model_type}"
                model.encoder.layer = torch.nn.ModuleList([layer for layer in model.encoder.layer[:num_layers]])
        elif hasattr(model, "transformer"):  # bert, roberta
            assert (
                0 <= num_layers <= len(model.transformer.layer)
            ), f"Invalid num_layers: num_layers should be between 0 and {len(model.transformer.layer)} for {model_type}"
            model.transformer.layer = torch.nn.ModuleList([layer for layer in model.transformer.layer[:num_layers]])
        else:
            raise ValueError("Not supported")
    else:
        if hasattr(model, "output_hidden_states"):
            model.output_hidden_states = True
        elif hasattr(model, "encoder"):
            model.encoder.output_hidden_states = True
        elif hasattr(model, "transformer"):
            model.transformer.output_hidden_states = True
        else:
            raise ValueError(f"Not supported model architecture: {model_type}")

    return model


def padding(arr, pad_token, dtype=torch.long):
    lens = torch.LongTensor([len(a) for a in arr])
    max_len = lens.max().item()
    padded = torch.ones(len(arr), max_len, dtype=dtype) * pad_token
    mask = torch.zeros(len(arr), max_len, dtype=torch.long)
    for i, a in enumerate(arr):
        padded[i, : lens[i]] = torch.tensor(a, dtype=dtype)
        mask[i, : lens[i]] = 1
    return padded, lens, mask


def bert_encode(model, x, attention_mask, tokenizer, all_layers=False, chunk_overlap=0.5):
    model.eval()
    with torch.no_grad():
        model_max_length = tokenizer.max_len if isinstance(tokenizer, GPT2Tokenizer) else tokenizer.model_max_length
        window_indices = get_window_indices(total_seq_length=x.shape[-1], encoder_max_length=model_max_length, chunk_overlap=chunk_overlap)

        chunk_output = []
        for context_start_ind, context_end_ind, update_start_ind, update_end_ind in window_indices:
            chunk = x[:, context_start_ind:context_end_ind]
            chunk_attention_mask = attention_mask[:, context_start_ind:context_end_ind]
            out = model(chunk, attention_mask=chunk_attention_mask)
            
            if all_layers:
                emb = torch.stack(out[-1], dim=2)
            else:
                emb = out[0]
            emb = emb[:, update_start_ind:update_end_ind]
            chunk_output.append(emb)

    emb = torch.cat(chunk_output, dim=1)            

    return emb

def get_window_indices(total_seq_length, encoder_max_length, chunk_overlap):
    # Copied from SLED (Ivgy et al., 2022)
    # https://github.com/Mivg/SLED/blob/main/sled/modeling_sled.py#L467
    if total_seq_length <= encoder_max_length:
        return [(0, total_seq_length, 0, total_seq_length)]
    else:
        window_margin = int(encoder_max_length * chunk_overlap / 2)
        results = []
        stride = encoder_max_length - 2 * window_margin
        # if self.chunk_overlap == 0:
        #     stride = self.model_encoder_max_len
        context_start = update_start_ind = 0
        context_end = encoder_max_length
        update_end_ind = context_end - window_margin
        # first window always should update from the beginning
        results.append((context_start, context_end, update_start_ind, update_end_ind))  

        while context_end < total_seq_length:
            context_end = min(total_seq_length, context_end + stride)
            context_start = (
                context_start + stride if context_end < total_seq_length else total_seq_length - encoder_max_length
            )
            update_start_ind = max(update_start_ind + stride, update_end_ind)
            # last window always should update until the end
            update_end_ind = (
                min(total_seq_length, update_end_ind + stride) if context_end < total_seq_length else total_seq_length
            )

            cs, ce, us, ue = context_start, context_end, update_start_ind - context_start, \
                                update_end_ind - context_start

            results.append((cs, ce, us, ue))
        return results

def process(a, tokenizer=None):
    if tokenizer is not None:
        a = sent_encode(tokenizer, a)
    return set(a)


def get_idf_dict(arr, tokenizer, nthreads=4):
    """
    Returns mapping from word piece index to its inverse document frequency.


    Args:
        - :param: `arr` (list of str) : sentences to process.
        - :param: `tokenizer` : a BERT tokenizer corresponds to `model`.
        - :param: `nthreads` (int) : number of CPU threads to use
    """
    idf_count = Counter()
    num_docs = len(arr)

    process_partial = partial(process, tokenizer=tokenizer)

    with Pool(nthreads) as p:
        idf_count.update(chain.from_iterable(p.map(process_partial, arr)))

    idf_dict = defaultdict(lambda: log((num_docs + 1) / (1)))
    idf_dict.update({idx: log((num_docs + 1) / (c + 1)) for (idx, c) in idf_count.items()})
    return idf_dict


def collate_idf(arr, tokenizer, idf_dict, device="cuda:0"):
    """
    Helper function that pads a list of sentences to hvae the same length and
    loads idf score for words in the sentences.

    Args:
        - :param: `arr` (list of str): sentences to process.
        - :param: `tokenize` : a function that takes a string and return list
                  of tokens.
        - :param: `numericalize` : a function that takes a list of tokens and
                  return list of token indexes.
        - :param: `idf_dict` (dict): mapping a word piece index to its
                               inverse document frequency
        - :param: `pad` (str): the padding token.
        - :param: `device` (str): device to use, e.g. 'cpu' or 'cuda'
    """
    arr = [sent_encode(tokenizer, a) for a in arr]

    idf_weights = [[idf_dict[i] for i in a] for a in arr]

    pad_token = tokenizer.pad_token_id

    padded, lens, mask = padding(arr, pad_token, dtype=torch.long)
    padded_idf, _, _ = padding(idf_weights, 0, dtype=torch.float)

    padded = padded.to(device=device)
    mask = mask.to(device=device)
    lens = lens.to(device=device)
    return padded, padded_idf, lens, mask


def get_bert_embedding(all_sens, model, tokenizer, idf_dict, batch_size=-1, device="cuda:0", all_layers=False, chunk_overlap=0.5):
    """
    Compute BERT embedding in batches.

    Args:
        - :param: `all_sens` (list of str) : sentences to encode.
        - :param: `model` : a BERT model from `pytorch_pretrained_bert`.
        - :param: `tokenizer` : a BERT tokenizer corresponds to `model`.
        - :param: `idf_dict` (dict) : mapping a word piece index to its
                               inverse document frequency
        - :param: `device` (str): device to use, e.g. 'cpu' or 'cuda'
    """

    padded_sens, padded_idf, lens, mask = collate_idf(all_sens, tokenizer, idf_dict, device=device)

    if batch_size == -1:
        batch_size = len(all_sens)

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(all_sens), batch_size):
            batch_embedding = bert_encode(
                model, padded_sens[i : i + batch_size], attention_mask=mask[i : i + batch_size], all_layers=all_layers,
                tokenizer=tokenizer,
                chunk_overlap=chunk_overlap,
            )
            embeddings.append(batch_embedding)
            del batch_embedding

    total_embedding = torch.cat(embeddings, dim=0)

    return total_embedding, mask, padded_idf


def greedy_cos_idf(ref_embedding, ref_masks, ref_idf, hyp_embedding, hyp_masks, hyp_idf, all_layers=False):
    """
    Compute greedy matching based on cosine similarity.

    Args:
        - :param: `ref_embedding` (torch.Tensor):
                   embeddings of reference sentences, BxKxd,
                   B: batch size, K: longest length, d: bert dimenison
        - :param: `ref_lens` (list of int): list of reference sentence length.
        - :param: `ref_masks` (torch.LongTensor): BxKxK, BERT attention mask for
                   reference sentences.
        - :param: `ref_idf` (torch.Tensor): BxK, idf score of each word
                   piece in the reference setence
        - :param: `hyp_embedding` (torch.Tensor):
                   embeddings of candidate sentences, BxKxd,
                   B: batch size, K: longest length, d: bert dimenison
        - :param: `hyp_lens` (list of int): list of candidate sentence length.
        - :param: `hyp_masks` (torch.LongTensor): BxKxK, BERT attention mask for
                   candidate sentences.
        - :param: `hyp_idf` (torch.Tensor): BxK, idf score of each word
                   piece in the candidate setence
    """
    ref_embedding.div_(torch.norm(ref_embedding, dim=-1).unsqueeze(-1))
    hyp_embedding.div_(torch.norm(hyp_embedding, dim=-1).unsqueeze(-1))

    if all_layers:
        B, _, L, D = hyp_embedding.size()
        hyp_embedding = hyp_embedding.transpose(1, 2).transpose(0, 1).contiguous().view(L * B, hyp_embedding.size(1), D)
        ref_embedding = ref_embedding.transpose(1, 2).transpose(0, 1).contiguous().view(L * B, ref_embedding.size(1), D)
    batch_size = ref_embedding.size(0)
    sim = torch.bmm(hyp_embedding, ref_embedding.transpose(1, 2))
    masks = torch.bmm(hyp_masks.unsqueeze(2).float(), ref_masks.unsqueeze(1).float())
    if all_layers:
        masks = masks.unsqueeze(0).expand(L, -1, -1, -1).contiguous().view_as(sim)
    else:
        masks = masks.expand(batch_size, -1, -1).contiguous().view_as(sim)

    masks = masks.float().to(sim.device)
    sim = sim * masks

    word_precision = sim.max(dim=2)[0]
    word_recall = sim.max(dim=1)[0]

    hyp_idf.div_(hyp_idf.sum(dim=1, keepdim=True))
    ref_idf.div_(ref_idf.sum(dim=1, keepdim=True))
    precision_scale = hyp_idf.to(word_precision.device)
    recall_scale = ref_idf.to(word_recall.device)
    if all_layers:
        precision_scale = precision_scale.unsqueeze(0).expand(L, B, -1).contiguous().view_as(word_precision)
        recall_scale = recall_scale.unsqueeze(0).expand(L, B, -1).contiguous().view_as(word_recall)
    P = (word_precision * precision_scale).sum(dim=1)
    R = (word_recall * recall_scale).sum(dim=1)
    F = 2 * P * R / (P + R)

    # Uri: computing F3 as in meteor
    F3 = 10 * P * R / (9 * P + R)

    hyp_zero_mask = hyp_masks.sum(dim=1).eq(2)
    ref_zero_mask = ref_masks.sum(dim=1).eq(2)

    if all_layers:
        P = P.view(L, B)
        R = R.view(L, B)
        F = F.view(L, B)
        F3 = F3.view(L, B)

    if torch.any(hyp_zero_mask):
        print("Warning: Empty candidate sentence detected; setting precision and recall to be 0.", file=sys.stderr)
        P = P.masked_fill(hyp_zero_mask, 0.0)
        R = R.masked_fill(hyp_zero_mask, 0.0)

    if torch.any(ref_zero_mask):
        print("Warning: Empty reference sentence detected; setting precision and recall to be 0.", file=sys.stderr)
        P = P.masked_fill(ref_zero_mask, 0.0)
        R = R.masked_fill(ref_zero_mask, 0.0)

    F = F.masked_fill(torch.isnan(F), 0.0)
    F3 = F3.masked_fill(torch.isnan(F3), 0.0)

    return P, R, F, F3


def max_over_refs(preds, boundaries):
    # The pair dimension precedes the metrics, with an optional leading layer axis.
    return torch.stack(
        [preds[..., start:end, :].max(dim=-2)[0] for start, end in boundaries],
        dim=-2,
    )


def bert_cos_score_idf(
    model, refs, hyps, tokenizer, idf_dict, verbose=False, batch_size=64, device="cuda:0", all_layers=False, 
    no_punc=False, sources=None, chunk_overlap=0.5
):
    """
    Compute BERTScore.

    Args:
        - :param: `model` : a BERT model in `pytorch_pretrained_bert`
        - :param: `refs` (list of str): reference sentences
        - :param: `hyps` (list of str): candidate sentences
        - :param: `tokenzier` : a BERT tokenizer corresponds to `model`
        - :param: `idf_dict` : a dictionary mapping a word piece index to its
                               inverse document frequency
        - :param: `verbose` (bool): turn on intermediate status update
        - :param: `batch_size` (int): bert score processing batch size
        - :param: `device` (str): device to use, e.g. 'cpu' or 'cuda'
    """
    preds = []
    refs = [r.strip() for r in refs]
    hyps = [h.strip() for h in hyps]

    if sources is None:
        def dedup_and_sort(l):
            return sorted(list(set(l)), key=lambda x: len(x.split(" ")), reverse=True)
    else:
        assert len(hyps) == len(sources)
        assert len(refs) == len(sources)
        sources = [f'{s.strip()} \n' for s in sources]
        hyps = [f'{s}{h}'.strip() for s,h in zip(sources, hyps)]
        refs = [f'{s}{r}'.strip() for s,r in zip(sources, refs)]

        # we need to do this because later we do:
        # sentences = dedup_and_sort(refs + hyps)
        sources_to_trim = sources * 2
        
        # don't dedup and don't sort, so we will be able to mask the sources later
        dedup_and_sort = lambda l: l

    sentences = dedup_and_sort(refs + hyps)
    embs = []
    iter_range = range(0, len(sentences), batch_size)
    if verbose:
        print("computing bert embedding.")
        iter_range = tqdm(iter_range)
    stats_dict = dict()
    for batch_start in iter_range:
        sen_batch = [sen.strip() for sen in sentences[batch_start : batch_start + batch_size]]
        embs, masks, padded_idf = get_bert_embedding(
            sen_batch, model, tokenizer, idf_dict, device=device, all_layers=all_layers,
            chunk_overlap=chunk_overlap
        )
        embs = embs.cpu()
        masks = masks.cpu()
        padded_idf = padded_idf.cpu()
        for i, sen in enumerate(sen_batch):
            sequence_len = masks[i].sum().item()
            emb = embs[i, :sequence_len]
            idf = padded_idf[i, :sequence_len]
            tokens = tokenizer.convert_ids_to_tokens(tokenizer(sen)['input_ids'])
            if sources is not None:
                sources_batch = sources_to_trim[batch_start : batch_start + batch_size]
                src = sources_batch[i]
                source_length = 0
                for j in range(len(tokens)):
                    if src.startswith(tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens[:j])).removeprefix(tokenizer.bos_token)):
                        source_length = j
                    else:
                        break
                # The input is of the format: "<bos> <source> <code> <eos>"
                # So we take "<bos> <code> <eos>", removing the source
                emb = torch.cat([emb[0].unsqueeze(0), emb[source_length:]], axis=0)
                idf = torch.cat([idf[0].unsqueeze(0), idf[source_length:]], axis=0)
                tokens = tokens[0:1] + tokens[source_length:]
            if no_punc:
                mask = mark_all_punc_tokens(tokens)
                emb = emb[mask]
                idf = idf[mask]

            # Equal concatenated text can have different source/code boundaries.
            key = (src, sen) if sources is not None else sen
            stats_dict[key] = (emb, idf)

    if sources is not None:
        refs = list(zip(sources, refs))
        hyps = list(zip(sources, hyps))

    def pad_batch_stats(sen_batch, stats_dict, device):
        stats = [stats_dict[s] for s in sen_batch]
        emb, idf = zip(*stats)
        emb = [e.to(device) for e in emb]
        idf = [i.to(device) for i in idf]
        lens = [e.size(0) for e in emb]
        emb_pad = pad_sequence(emb, batch_first=True, padding_value=2.0)
        idf_pad = pad_sequence(idf, batch_first=True)

        def length_to_mask(lens):
            lens = torch.tensor(lens, dtype=torch.long)
            max_len = max(lens)
            base = torch.arange(max_len, dtype=torch.long).expand(len(lens), max_len)
            return base < lens.unsqueeze(1)

        pad_mask = length_to_mask(lens).to(device)
        return emb_pad, pad_mask, idf_pad

    device = next(model.parameters()).device
    iter_range = range(0, len(refs), batch_size)
    if verbose:
        print("computing greedy matching.")
        iter_range = tqdm(iter_range)

    with torch.no_grad():
        for batch_start in iter_range:
            batch_refs = refs[batch_start : batch_start + batch_size]
            batch_hyps = hyps[batch_start : batch_start + batch_size]
            ref_stats = pad_batch_stats(batch_refs, stats_dict, device)
            hyp_stats = pad_batch_stats(batch_hyps, stats_dict, device)

            P, R, F1, F3 = greedy_cos_idf(*ref_stats, *hyp_stats, all_layers)
            preds.append(torch.stack((P, R, F1, F3), dim=-1).cpu())
    preds = torch.cat(preds, dim=1 if all_layers else 0)
    return preds

def mark_all_punc_tokens(tokens):
    whitespace_token='\u0120'
    newline_token = '\u010a'
    tab_token = '\u0109'

    def all_punc(tok):
        return all(c in (set(string.punctuation) - set('+-*/&|~')) for c in tok)

    def strip_whitespace(tok):
        return tok.strip(whitespace_token + newline_token + tab_token)

    return torch.tensor([not all_punc(strip_whitespace(tok)) for tok in tokens])

def get_hash(model, num_layers, idf, rescale_with_baseline, use_custom_baseline):
    msg = "{}_L{}{}".format(
        model, num_layers, "_idf" if idf else "_no-idf",
    )
    if rescale_with_baseline:
        if use_custom_baseline:
            msg += "-custom-rescaled"
        else:
            msg += "-rescaled"
    return msg


def cache_scibert(model_type, cache_folder="~/.cache/torch/transformers"):
    if not model_type.startswith("scibert"):
        return model_type

    underscore_model_type = model_type.replace("-", "_")
    cache_folder = os.path.abspath(cache_folder)
    filename = os.path.join(cache_folder, underscore_model_type)

    # download SciBERT models
    if not os.path.exists(filename):
        cmd = f"mkdir -p {cache_folder}; cd {cache_folder};"
        cmd += f"wget {SCIBERT_URL_DICT[model_type]}; tar -xvf {underscore_model_type}.tar;"
        cmd += (
            f"rm -f {underscore_model_type}.tar ; cd {underscore_model_type}; tar -zxvf weights.tar.gz; mv weights/* .;"
        )
        cmd += f"rm -f weights.tar.gz; rmdir weights; mv bert_config.json config.json;"
        print(cmd)
        print(f"downloading {model_type} model")
        os.system(cmd)

    # fix the missing files in scibert
    json_file = os.path.join(filename, "special_tokens_map.json")
    if not os.path.exists(json_file):
        with open(json_file, "w") as f:
            print(
                '{"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]"}',
                file=f,
            )

    json_file = os.path.join(filename, "added_tokens.json")
    if not os.path.exists(json_file):
        with open(json_file, "w") as f:
            print("{}", file=f)

    if "uncased" in model_type:
        json_file = os.path.join(filename, "tokenizer_config.json")
        if not os.path.exists(json_file):
            with open(json_file, "w") as f:
                print('{"do_lower_case": true, "max_len": 512, "init_inputs": []}', file=f)

    return filename

