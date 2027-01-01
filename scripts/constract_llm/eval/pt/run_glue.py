#!/usr/bin/env python
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Finetuning the library models for sequence classification on GLUE."""
# You can also adapt this script on your own text classification task. Pointers for this are left as comments.

import logging
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import datasets
import evaluate
import fire
import numpy as np
import torch
import transformers
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    PretrainedConfig,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from mirei.common.utils.cli_utils import load_cli_config
from mirei.constract_llm.eval.jglue.config import (
    JGLUE_TASKS,
    TASK_TO_KEYS,
    get_benchmark_dataset_spec,
)
from mirei.constract_llm.eval.jglue.data_class.data_training_arguments import (
    DataTrainingArguments,
)
from mirei.constract_llm.eval.jglue.data_class.model_arguments import ModelArguments

logger = logging.getLogger(__name__)


def _setup_logging(training_args: TrainingArguments) -> None:
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()


def _ensure_pad_token(tokenizer: Any, model: Any) -> None:
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError('Tokenizer has neither a pad token nor an EOS token.')
        logger.warning('Tokenizer does not have a pad token. Using EOS token as pad token.')
        tokenizer.pad_token = tokenizer.eos_token

    model.config.pad_token_id = tokenizer.pad_token_id


def _load_metric(task_name: str | None, *, is_regression: bool, cache_dir: str | None) -> Any:
    if task_name == 'JSTS':
        return evaluate.load('glue', 'stsb')
    if task_name == 'JNLI':
        return evaluate.load('glue', 'mnli')
    if task_name in ('JCoLA', 'cola'):
        return evaluate.combine(
            [
                evaluate.load('accuracy', cache_dir=cache_dir),
                evaluate.load('glue', 'cola', cache_dir=cache_dir),
            ]
        )
    if task_name is not None:
        return evaluate.load('glue', task_name, cache_dir=cache_dir)
    if is_regression:
        return evaluate.load('mse', cache_dir=cache_dir)
    return evaluate.load('accuracy', cache_dir=cache_dir)


def _add_combined_score(result: dict[str, float], *, task_name: str | None) -> dict[str, float]:
    if len(result) > 1 and task_name not in ('JCoLA', 'cola'):
        result['combined_score'] = np.mean(list(result.values())).item()
    return result


def main(config_file_path: str | Path, **kwargs: Any) -> None:
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(load_cli_config(config_file_path, **kwargs))

    # Setup logging
    _setup_logging(training_args)

    # Log on each process the small summary:
    logger.warning(
        f'Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, '
        + f'distributed training: {training_args.parallel_mode.value == "distributed"}, 16-bits training: {training_args.fp16}'
    )
    logger.info(f'Training/evaluation parameters {training_args}')

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f'Output directory ({training_args.output_dir}) already exists and is not empty. '
                'Use --overwrite_output_dir to overcome.'
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f'Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change '
                'the `--output_dir` or add `--overwrite_output_dir` to train from scratch.'
            )

    # Set seed before initializing model.
    set_seed(training_args.seed)

    logger.info('Loading datasets...')
    if data_args.task_name is not None:
        dataset_spec = get_benchmark_dataset_spec(
            data_args.task_name,
            dataset_name=data_args.dataset_name,
            dataset_config_name=data_args.dataset_config_name,
        )
        logger.info(
            f'Loading {dataset_spec.benchmark_name.upper()} dataset '
            f'{dataset_spec.dataset_name}/{dataset_spec.dataset_config_name}...'
        )
        raw_datasets = load_dataset(
            dataset_spec.dataset_name,
            dataset_spec.dataset_config_name,
            cache_dir=model_args.cache_dir,
            revision=data_args.dataset_revision,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
        )
    elif data_args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            revision=data_args.dataset_revision,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
        )
    else:
        # Loading a dataset from your local files.
        # CSV/JSON training and evaluation files are needed.
        data_files = {
            'train': data_args.train_file,
            'validation': data_args.validation_file,
        }

        # Get the test dataset: you can provide your own CSV/JSON test file (see below)
        # when you use `do_predict` without specifying a GLUE benchmark task.
        if training_args.do_predict:
            if data_args.test_file is not None:
                train_extension = data_args.train_file.split('.')[-1]
                test_extension = data_args.test_file.split('.')[-1]
                assert test_extension == train_extension, (
                    '`test_file` should have the same extension (csv or json) as `train_file`.'
                )
                data_files['test'] = data_args.test_file
            else:
                raise ValueError('Need either a GLUE task or a test file for `do_predict`.')

        for key in data_files.keys():
            logger.info(f'load a local file for {key}: {data_files[key]}')

        if data_args.train_file.endswith('.csv'):
            # Loading a dataset from local csv files
            raw_datasets = load_dataset(
                'csv',
                data_files=data_files,
                cache_dir=model_args.cache_dir,
                token=model_args.token,
            )
        else:
            # Loading a dataset from local json files
            raw_datasets = load_dataset(
                'json',
                data_files=data_files,
                cache_dir=model_args.cache_dir,
                token=model_args.token,
            )

    # Labels
    if data_args.task_name is not None:
        is_regression = data_args.task_name == 'stsb' or data_args.task_name == 'JSTS'
        if not is_regression:
            label_list = raw_datasets['train'].features['label'].names
            num_labels = len(label_list)
        else:
            num_labels = 1
    else:
        # Trying to have good defaults here, don't hesitate to tweak to your needs.
        is_regression = raw_datasets['train'].features['label'].dtype in [
            'float32',
            'float64',
        ]
        if is_regression:
            num_labels = 1
        else:
            # A useful fast method:
            # https://huggingface.co/docs/datasets/package_reference/main_classes#datasets.Dataset.unique
            label_list = raw_datasets['train'].unique('label')
            label_list.sort()  # Let's sort it for determinism
            num_labels = len(label_list)

    logger.info('Loading Model and Tokenizer...')
    config = AutoConfig.from_pretrained(
        (model_args.config_name if model_args.config_name else model_args.model_name_or_path),
        num_labels=num_labels,
        finetuning_task=data_args.task_name,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        (model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path),
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    tokenizer.padding_side = 'right'
    if data_args.force_add_bos_token:
        if getattr(tokenizer, 'add_bos_token', None) is False and tokenizer.bos_token_id is not None:
            tokenizer.add_bos_token = True
            logger.info('force_add_bos_token: enabled BOS prepending on the tokenizer')
        elif tokenizer.bos_token_id is None and tokenizer.eos_token_id is not None and tokenizer.is_fast:
            from tokenizers.processors import TemplateProcessing

            tokenizer._tokenizer.post_processor = TemplateProcessing(
                single=f'{tokenizer.eos_token} $A',
                pair=f'{tokenizer.eos_token} $A $B:1',
                special_tokens=[(tokenizer.eos_token, tokenizer.eos_token_id)],
            )
            logger.info('force_add_bos_token: no BOS available; prepending EOS as the dedicated first token')
        else:
            logger.warning('force_add_bos_token requested but the tokenizer does not support it; ignoring')
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool('.ckpt' in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
        attn_implementation=model_args.attn_implementation,
    )

    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    _ensure_pad_token(tokenizer, model)

    padding_probe = tokenizer(
        ['padding probe', 'a longer padding probe'],
        padding='max_length',
        max_length=16,
        truncation=True,
        return_attention_mask=True,
    )
    if tokenizer.padding_side != 'right' or any(
        mask[0] != 1 or mask[-1] != 0 for mask in padding_probe['attention_mask']
    ):
        raise RuntimeError(
            f'Right-padding preflight failed: padding_side={tokenizer.padding_side} '
            f'attention_mask={padding_probe["attention_mask"]}'
        )
    logger.info('tokenizer_padding_side=right padding_preflight=passed')

    # Preprocessing the raw_datasets
    if data_args.task_name is not None:
        sentence1_key, sentence2_key = TASK_TO_KEYS[data_args.task_name]
    else:
        # Again, we try to have some nice defaults but don't hesitate to tweak to your use case.
        non_label_column_names = [name for name in raw_datasets['train'].column_names if name != 'label']
        if 'sentence1' in non_label_column_names and 'sentence2' in non_label_column_names:
            sentence1_key, sentence2_key = 'sentence1', 'sentence2'
        else:
            if len(non_label_column_names) >= 2:
                sentence1_key, sentence2_key = non_label_column_names[:2]
            else:
                sentence1_key, sentence2_key = non_label_column_names[0], None

    # Padding strategy
    if data_args.pad_to_max_length:
        padding = 'max_length'
    else:
        # We will pad later, dynamically at batch creation, to the max sequence length in each batch
        padding = False

    # Some models have set the order of the labels to use, so let's make sure we do use it.
    label_to_id = None
    if (
        model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id
        and data_args.task_name is not None
        and not is_regression
    ):
        # Some have all caps in their config, some don't.
        label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
        if sorted(label_name_to_id.keys()) == sorted(label_list):
            label_to_id = {i: int(label_name_to_id[label_list[i]]) for i in range(num_labels)}
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't match the dataset: "
                f'model labels: {sorted(label_name_to_id.keys())}, dataset labels: {sorted(label_list)}.'
                '\nIgnoring the model labels as a result.',
            )
    elif data_args.task_name is None and not is_regression:
        label_to_id = {v: i for i, v in enumerate(label_list)}

    if label_to_id is not None:
        model.config.label2id = label_to_id
        model.config.id2label = {id: label for label, id in config.label2id.items()}
    elif data_args.task_name is not None and not is_regression:
        model.config.label2id = {l: i for i, l in enumerate(label_list)}
        model.config.id2label = {id: label for label, id in config.label2id.items()}

    if data_args.max_seq_length > tokenizer.model_max_length:
        logger.warning(
            f'The max_seq_length passed ({data_args.max_seq_length}) is larger than the maximum length for the '
            f'model ({tokenizer.model_max_length}). Using max_seq_length={tokenizer.model_max_length}.'
        )
    max_seq_length = min(data_args.max_seq_length, tokenizer.model_max_length)

    def preprocess_function(examples):
        # Tokenize the texts
        args = (
            (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(*args, padding=padding, max_length=max_seq_length, truncation=True)

        # Map labels to IDs (not necessary for GLUE tasks)
        if label_to_id is not None and 'label' in examples:
            result['label'] = [(label_to_id[l] if l != -1 else -1) for l in examples['label']]
        return result

    with training_args.main_process_first(desc='dataset map pre-processing'):
        raw_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            load_from_cache_file=not data_args.overwrite_cache,
            desc='Running tokenizer on dataset',
        )

    def print_class_distribution(dataset, split_name):
        label_counts = Counter(dataset['label'])
        total = sum(label_counts.values())
        logger.info(f'Class distribution in {split_name} set:')
        for label, count in label_counts.items():
            logger.info(f'  Label {label}: {count} ({count / total:.2%})')

    if training_args.do_train:
        if 'train' not in raw_datasets:
            raise ValueError('--do_train requires a train dataset')
        train_dataset = raw_datasets['train']
        if data_args.max_train_samples is not None:
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))
        print_class_distribution(train_dataset, 'train')

    if training_args.do_eval:
        if 'validation' not in raw_datasets and 'validation_matched' not in raw_datasets:
            raise ValueError('--do_eval requires a validation dataset')
        eval_dataset = raw_datasets['validation_matched' if data_args.task_name == 'mnli' else 'validation']
        if data_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        print_class_distribution(eval_dataset, 'validation')

    # if training_args.do_predict or data_args.task_name is not None or data_args.test_file is not None:
    if training_args.do_predict:
        if 'test' not in raw_datasets and 'test_matched' not in raw_datasets:
            raise ValueError('--do_predict requires a test dataset')
        predict_dataset = raw_datasets['test_matched' if data_args.task_name == 'mnli' else 'test']
        if data_args.max_predict_samples is not None:
            max_predict_samples = min(len(predict_dataset), data_args.max_predict_samples)
            predict_dataset = predict_dataset.select(range(max_predict_samples))
        print_class_distribution(predict_dataset, 'test')

    # Log a few random samples from the training set:
    if training_args.do_train:
        for index in random.sample(range(len(train_dataset)), 3):
            logger.info(f'Sample {index} of the training set: {train_dataset[index]}.')

    # Get the metric function
    metric = _load_metric(
        data_args.task_name,
        is_regression=is_regression,
        cache_dir=model_args.cache_dir,
    )

    # You can define your custom compute_metrics function. It takes an `EvalPrediction` object (a namedtuple with a
    # predictions and label_ids field) and has to return a dictionary string to float.
    def compute_metrics(p: EvalPrediction):
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        labels = p.label_ids
        if not training_args.eval_do_concat_batches:
            preds = np.concatenate(preds, axis=0)
            labels = np.concatenate(p.label_ids, axis=0)
        preds = np.squeeze(preds) if is_regression else np.argmax(preds, axis=1)
        result = metric.compute(predictions=preds, references=labels)
        return _add_combined_score(result, task_name=data_args.task_name)

    # Data collator will default to DataCollatorWithPadding when the tokenizer is passed to Trainer, so we change it if
    # we already did the padding.
    if data_args.pad_to_max_length:
        data_collator = default_data_collator
    elif training_args.fp16:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = None

    class FiniteMetricTrainer(Trainer):
        def evaluate(self, *args, **kwargs):
            metrics = super().evaluate(*args, **kwargs)
            non_finite_metrics = {
                key: value
                for key, value in metrics.items()
                if isinstance(value, (float, np.floating)) and not np.isfinite(value)
            }
            if non_finite_metrics:
                raise RuntimeError(f'Non-finite evaluation metrics: {non_finite_metrics}')
            return metrics

    # Initialize our Trainer
    trainer = FiniteMetricTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        metrics = train_result.metrics
        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics['train_samples'] = min(max_train_samples, len(train_dataset))

        trainer.save_model()  # Saves the tokenizer too for easy upload

        trainer.log_metrics('train', metrics)
        trainer.save_metrics('train', metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        # bf16_full_eval casts the parameters after training; ModernBERT's compiled MLP would keep reading the old ones.
        torch._dynamo.reset()
        logger.info('*** Evaluate ***')
        # The best checkpoint is loaded by now; schedulefree's optimizer.eval() would shift it towards the last step's
        # state, and crashes on bf16_full_eval's cast.
        trainer.optimizer = None

        # Loop to handle MNLI double evaluation (matched, mis-matched)
        tasks = [data_args.task_name]
        eval_datasets = [eval_dataset]
        if data_args.task_name == 'mnli':
            tasks.append('mnli-mm')
            valid_mm_dataset = raw_datasets['validation_mismatched']
            if data_args.max_eval_samples is not None:
                max_eval_samples = min(len(valid_mm_dataset), data_args.max_eval_samples)
                valid_mm_dataset = valid_mm_dataset.select(range(max_eval_samples))
            eval_datasets.append(valid_mm_dataset)
            combined = {}

        for eval_dataset, task in zip(eval_datasets, tasks):
            metrics = trainer.evaluate(eval_dataset=eval_dataset)

            max_eval_samples = (
                data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
            )
            metrics['eval_samples'] = min(max_eval_samples, len(eval_dataset))

            if task == 'mnli-mm':
                metrics = {k + '_mm': v for k, v in metrics.items()}
            if task is not None and 'mnli' in task:
                combined.update(metrics)

            trainer.log_metrics('eval', metrics)
            trainer.save_metrics('eval', combined if task is not None and 'mnli' in task else metrics)

    if training_args.do_predict:
        logger.info('*** Predict ***')

        # Loop to handle MNLI double evaluation (matched, mis-matched)
        tasks = [data_args.task_name]
        predict_datasets = [predict_dataset]
        if data_args.task_name == 'mnli':
            tasks.append('mnli-mm')
            predict_datasets.append(raw_datasets['test_mismatched'])

        for predict_dataset, task in zip(predict_datasets, tasks):
            # Removing the `label` columns because it contains -1 and Trainer won't like that.
            predict_dataset = predict_dataset.remove_columns('label')
            predictions = trainer.predict(predict_dataset, metric_key_prefix='predict').predictions
            predictions = np.squeeze(predictions) if is_regression else np.argmax(predictions, axis=1)

            output_predict_file = os.path.join(training_args.output_dir, f'predict_results_{task}.txt')
            if trainer.is_world_process_zero():
                with open(output_predict_file, 'w') as writer:
                    logger.info(f'***** Predict results {task} *****')
                    writer.write('index\tprediction\n')
                    for index, item in enumerate(predictions):
                        if is_regression:
                            writer.write(f'{index}\t{item:3.3f}\n')
                        else:
                            item = label_list[item]
                            writer.write(f'{index}\t{item}\n')

    kwargs = {
        'finetuned_from': model_args.model_name_or_path,
        'tasks': 'text-classification',
    }
    if data_args.task_name is not None:
        if data_args.task_name in JGLUE_TASKS:
            kwargs['language'] = 'ja'
            kwargs['dataset_tags'] = 'jglue'
            kwargs['dataset_args'] = data_args.task_name
            kwargs['dataset'] = f'JGLUE {data_args.task_name.upper()}'
        else:
            kwargs['language'] = 'en'
            kwargs['dataset_tags'] = 'glue'
            kwargs['dataset_args'] = data_args.task_name
            kwargs['dataset'] = f'GLUE {data_args.task_name.upper()}'

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    fire.Fire(main)


if __name__ == '__main__':
    fire.Fire(main)
