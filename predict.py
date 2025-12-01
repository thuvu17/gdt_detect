import torch
from train import MLP
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc, confusion_matrix, accuracy_score,
    precision_score, recall_score, classification_report, log_loss
)
import numpy as np
import scanpy as sc
import pandas as pd
import argparse
import joblib
import os
import matplotlib.pyplot as plt

import hydra
from omegaconf import OmegaConf, DictConfig

def load_model(model_type, model_path, input_size=None):

    if model_type == 'lasso':
        model = joblib.load(model_path)
    elif model_type == 'random_forest':
        model = joblib.load(model_path)
    elif model_type == 'mlp':
        model = MLP(input_size=input_size, hidden_size=64, output_size=1, dropout_rate=0.5)
        model.load_state_dict(torch.load(model_path))
        model.eval()
    else:
        raise ValueError("Invalid model type. Choose from: lasso, random_forest, mlp")
    return model

def predict(model, X):
    if isinstance(model, MLP):
        with torch.no_grad():
            inputs = torch.tensor(X, dtype=torch.float32)
            outputs = model(inputs).squeeze().numpy()
            predictions = (outputs >= 0.5).astype(int)
    else:
        predictions = model.predict(X)
    return predictions

def predict_proba(model, X):
    if isinstance(model, MLP):
        with torch.no_grad():
            inputs = torch.tensor(X, dtype=torch.float32)
            outputs = model(inputs).squeeze().numpy()
            probabilities = torch.sigmoid(torch.tensor(outputs)).numpy()
    else:
        probabilities = model.predict_proba(X)[:, 1]
    return probabilities

def slience_genes(adata, model_adata, selected_genes):
    # slience selected_genes by using median expression in model_adata
    gene_indices = [adata.var_names.get_loc(gene) for gene in selected_genes if gene in adata.var_names]
    median_expression = model_adata[:, selected_genes].layers['scVI_corrected'].mean(axis=0)
    for i, gene_idx in enumerate(gene_indices):
        adata.layers['scVI_corrected'][:, gene_idx] = median_expression[i]
    return adata

def align_genes(adata, model_adata, model_genes):
    # use median to fill missing genes in adata
    missing_genes = list(set(model_genes) - set(adata.var_names))
    if missing_genes:
        adata = slience_genes(adata, model_adata, missing_genes)
    # ensure adata has the same genes order as model_genes
    adata = adata[:, model_genes]
    return adata

def intergrate_to_reference(adata, model_adata):
    # find common genes
    pass
    return adata

# @hydra.main(version_base=None, config_path="./", config_name="config.yaml")
def main():
    # cfg = OmegaConf.to_container(cfg, resolve=True)
    # cfg = OmegaConf.create(cfg)

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True, help='Type of model: lasso, random_forest, mlp')
    parser.add_argument('--model_path', type=str, default='model_output', help='Path to the trained model file')
    parser.add_argument('--input_data', type=str, default='data/ready/pbmc_3p5p_clean_gdt_scvi_integrated.h5ad', help='Path to input data file (e.g., h5ad)')
    parser.add_argument('--output_path', type=str, default='evaluation_results', help='Path to save prediction results')
    parser.add_argument('--model_data', type=str, default='./data/ready/pbmc_4k8k_clean_gdt_scvi_integrated.h5ad', help='Path to model data file (e.g., h5ad) for gene alignment')
    parser.add_argument('--silence_genes', type=str, default=None, help='Path to file with genes to silence')
    args = parser.parse_args()

    # Load model
    if args.model_type in ['lasso', 'random_forest']:
        model_path = args.model_path+'/' + args.model_type + '_final_model.pkl'
    else:
        model_path = args.model_path+'/' + args.model_type + '_final_model.pt'
    prediction_path = args.output_path + '/' + args.model_type + '_predictions.csv'
    os.makedirs(args.output_path, exist_ok=True)
    performance_path = args.output_path + '/' + args.model_type + '_performance.txt'
    os.makedirs(args.output_path, exist_ok=True)

    # Load data
    adata = sc.read_h5ad(args.input_data)

    model = load_model(args.model_type, model_path, input_size=adata.layers['scVI_corrected'].shape[1])

    if args.silence_genes:
        model_adata = sc.read_h5ad(args.model_data)
        with open(args.silence_genes, 'r') as f:
            genes_to_silence = [line.strip() for line in f]
        adata = slience_genes(adata, model_adata, genes_to_silence)

    # Encode labels
    y = adata.obs['is_gdt']

    # show label distribution
    print("Label distribution:")
    print(y.value_counts())

    # Predict
    if args.model_type == 'mlp':
        with torch.no_grad():
            adata_tensor = torch.tensor(adata.layers['scVI_corrected'], dtype=torch.float32)
            y = torch.tensor(y, dtype=torch.float32)
            logits = model(adata_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy().ravel()
            y = y.cpu().numpy().ravel()
            predictions = (probabilities > 0.5).astype(int)
    else:
        predictions = predict(model, adata.layers['scVI_corrected'])
        probabilities = predict_proba(model, adata.layers['scVI_corrected'])
    # evaluate
    accuracy = (predictions == y).mean()

    # Find threshold for ~95% sensitivity
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    target_sens = 0.95
    idx = np.argmin(np.abs(tpr - target_sens))
    thresh_95 = thresholds[idx]

    y_pred = (probabilities >= thresh_95).astype(int)
    
    auc = roc_auc_score(y, probabilities)
    recall = recall_score(y, y_pred)
    precision = precision_score(y, y_pred)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Prediction Accuracy: {round(accuracy, 5)}")
    print(f"Prediction AUC: {round(auc, 5)}")
    print(f"Precision: {round(precision, 5)}")
    print(f"Recall: {round(recall, 5)}")
    print(f"F1 Score: {round(f1, 5)}")

    # draw ROC curve
    fpr, tpr, _ = roc_curve(y, probabilities)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(args.output_path + '/' + args.model_type + '_roc_curve.png')
    plt.close()

    # Save performance
    with open(performance_path, 'w') as f:
        f.write(f"Accuracy: {round(accuracy, 5)}\n")
        f.write(f"AUC: {round(auc, 5)}\n")
        f.write(f"Precision: {round(precision, 5)}\n")
        f.write(f"Recall: {round(recall, 5)}\n")
        f.write(f"F1 Score: {round(f1, 5)}\n")
    # Save results
    results_df = pd.DataFrame({'Prediction': predictions, 'Probability': probabilities})
    results_df.to_csv(prediction_path, index=False)

if __name__ == '__main__':
    main()