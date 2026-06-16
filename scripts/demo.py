#!/usr/bin/env python3
"""
Chemiker end-to-end demo.

Demonstrates:
1. Tokenization (SMILES)
2. Fingerprints & similarity
3. Data preprocessing pipeline
4. TransformerGenerator forward pass and generation
5. Evaluation metrics
"""

import torch
from rdkit import Chem

from chemiker.tokenizers import get_tokenizer
from chemiker.representations.fingerprints import FingerprintGenerator, SimilarityCalculator
from chemiker.data.loaders import MoleculeData
from chemiker.data.preprocessing import MolecularDataPreprocessor, ProcessedMolecule
from chemiker.data.dataset import MolecularDataset
from chemiker.data.splitting import DataSplitter
from chemiker.config import ModelConfig, GenerationConfig, TrainingConfig
from chemiker.models import get_model
from chemiker.training.trainer import Trainer
from chemiker.training.callbacks import LoggingCallback
from chemiker.evaluation.metrics import evaluate_generation


def main():
    print('=' * 60)
    print('  Chemiker Demo')
    print('=' * 60)

    # ------------------------------------------------------------------
    # 1. Tokenization
    # ------------------------------------------------------------------
    print('\n--- 1. SMILES Tokenization ---')
    tok = get_tokenizer('smiles')
    test_smiles = [
        'CC(=O)Oc1ccccc1C(=O)O',       # Aspirin
        'CC(C)Cc1ccc(cc1)C(C)C(O)=O',   # Ibuprofen
        'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', # Caffeine
        'c1ccccc1',                       # Benzene
        'CCO',                            # Ethanol
    ]

    for smi in test_smiles:
        enc = tok.encode(smi)
        print(f'  {smi:40s} -> {len(enc.tokens)} tokens, valid={enc.is_valid}')

    # Round-trip test
    aspirin_enc = tok.encode(test_smiles[0])
    decoded = tok.decode(aspirin_enc.token_ids)
    print(f'\n  Round-trip: {test_smiles[0]} -> IDs -> {decoded}')

    # Augmentation
    variants = tok.augment(test_smiles[0], n=3)
    print(f'  Augmented variants: {variants}')

    print(f'  Vocabulary size: {tok.vocab_size}')

    # ------------------------------------------------------------------
    # 2. Fingerprints & Similarity
    # ------------------------------------------------------------------
    print('\n--- 2. Fingerprints & Similarity ---')
    fp_gen = FingerprintGenerator()
    sim_calc = SimilarityCalculator()

    mols = [Chem.MolFromSmiles(s) for s in test_smiles[:3]]
    names = ['Aspirin', 'Ibuprofen', 'Caffeine']

    for name, mol in zip(names, mols):
        fp = fp_gen.generate_morgan(mol)
        density = fp.fingerprint.sum() / fp.n_bits * 100
        print(f'  {name:12s}: Morgan {fp.n_bits} bits, {density:.1f}% on-bits')

    fp1 = fp_gen.generate_morgan(mols[0])
    fp2 = fp_gen.generate_morgan(mols[1])
    print(f'\n  Aspirin vs Ibuprofen Tanimoto: {sim_calc.tanimoto_similarity(fp1.fingerprint, fp2.fingerprint):.3f}')

    # ------------------------------------------------------------------
    # 3. Data Preprocessing
    # ------------------------------------------------------------------
    print('\n--- 3. Data Preprocessing ---')
    sample_data = [
        MoleculeData(smiles=s, mol_id=str(i), name=n)
        for i, (s, n) in enumerate(zip(test_smiles, ['Aspirin', 'Ibuprofen', 'Caffeine', 'Benzene', 'Ethanol']))
    ]

    preprocessor = MolecularDataPreprocessor(
        use_selfies=False,
        augment_smiles=True,
        num_augmentations=3,
    )
    processed = preprocessor.preprocess_batch(sample_data, include_augmentations=True, show_progress=False)
    print(f'  {len(sample_data)} molecules -> {len(processed)} representations (with augmentation)')

    # ------------------------------------------------------------------
    # 4. Dataset & Model
    # ------------------------------------------------------------------
    print('\n--- 4. Transformer Model ---')

    # Create dataset
    dataset = MolecularDataset(processed, representation='smiles')
    print(f'  Dataset size: {len(dataset)}, max_length: {dataset.max_length}')

    sample = dataset[0]
    print(f'  Sample keys: {list(sample.keys())}')
    print(f'  input_ids shape: {sample["input_ids"].shape}')

    # Create model
    model_config = ModelConfig(
        model_type='transformer',
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        max_seq_length=dataset.max_length + 10,
    )
    model = get_model('transformer', model_config, tok)
    print(f'  Model parameters: {model.num_parameters:,}')

    # Forward pass test
    batch = {
        'input_ids': sample['input_ids'].unsqueeze(0),
        'attention_mask': sample['attention_mask'].unsqueeze(0),
        'labels': sample['labels'].unsqueeze(0),
    }
    output = model(batch)
    print(f'  Forward pass loss: {output["loss"].item():.4f}')

    # ------------------------------------------------------------------
    # 5. Quick Training
    # ------------------------------------------------------------------
    print('\n--- 5. Quick Training (2 epochs) ---')

    # Split data
    train_data, val_data, test_data = DataSplitter.random_split(
        processed, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
    )

    train_dataset = MolecularDataset(train_data, representation='smiles', max_length=dataset.max_length)
    val_dataset = MolecularDataset(val_data, representation='smiles', max_length=dataset.max_length)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4)

    training_config = TrainingConfig(
        epochs=2,
        learning_rate=1e-3,
        gradient_clip=1.0,
        use_amp=False,
        warmup_steps=0,
        log_every_n_steps=5,
    )

    trainer = Trainer(
        config=training_config,
        callbacks=[LoggingCallback(log_every_n_steps=5)],
    )
    history = trainer.train(model, train_loader, val_loader, device=torch.device('cpu'))
    print(f'  Train losses: {[f"{l:.4f}" for l in history["train_loss"]]}')
    if history['val_loss']:
        print(f'  Val losses:   {[f"{l:.4f}" for l in history["val_loss"]]}')

    # ------------------------------------------------------------------
    # 6. Generation & Evaluation
    # ------------------------------------------------------------------
    print('\n--- 6. Generation & Evaluation ---')
    gen_config = GenerationConfig(
        temperature=1.0,
        top_k=20,
        top_p=0.9,
        max_length=model_config.max_seq_length,
        num_samples=10,
    )
    gen_output = model.generate(num_samples=10, generation_config=gen_config)

    valid_count = sum(gen_output.is_valid)
    print(f'  Generated {len(gen_output.sequences)} molecules, {valid_count} valid')
    for i, (smi, v) in enumerate(zip(gen_output.sequences, gen_output.is_valid)):
        status = 'valid' if v else 'invalid'
        print(f'    {i+1}. {smi or "(empty)":40s} [{status}]')

    # Evaluation metrics
    print('\n  Evaluation metrics:')
    metrics = evaluate_generation(gen_output.sequences, reference=test_smiles)
    print(f'    Validity:   {metrics["validity"]:.3f}')
    print(f'    Uniqueness: {metrics["uniqueness"]:.3f}')
    print(f'    Diversity:  {metrics["diversity"]:.3f}')

    # ------------------------------------------------------------------
    # 7. Model Registry
    # ------------------------------------------------------------------
    print('\n--- 7. Available Models ---')
    from chemiker.models.base import ModelRegistry
    print(f'  Registered models: {ModelRegistry.list_available()}')

    from chemiker.tokenizers.base import TokenizerRegistry
    print(f'  Registered tokenizers: {TokenizerRegistry.list_available()}')

    # ------------------------------------------------------------------
    # 8. Dataset Downloads
    # ------------------------------------------------------------------
    print('\n--- 8. Dataset Downloads ---')
    from chemiker.data.downloads import DataSourceRegistry, get_dataset

    print(f'  Available datasets: {DataSourceRegistry.list_available()}')

    for ds_name in DataSourceRegistry.list_available():
        ds = get_dataset(ds_name)
        ds_info = ds.info()
        auth_str = ' (auth required)' if ds_info.requires_auth else ''
        print(f'\n  {ds_info.name}{auth_str}:')
        print(f'    {ds_info.description[:80]}...')
        print(f'    ~{ds_info.num_molecules:,} molecules, format: {ds_info.format}')
        subsets = ds.list_subsets()
        if subsets:
            print(f'    Subsets: {", ".join(subsets.keys())}')

    print('\n' + '=' * 60)
    print('  Demo complete!')
    print('=' * 60)


if __name__ == '__main__':
    main()
