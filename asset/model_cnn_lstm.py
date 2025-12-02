import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import os
import matplotlib.pyplot as plt
import copy

# --- IMPORT MODELS ---
# Pastikan classifier_model.py dan cyclegan_model.py ada di folder yang sama
from classifier_model import UniversalTCDModel, train_svm_on_model
from cyclegan_model import Generator

# ==========================================
# KONFIGURASI EKSPERIMEN
# ==========================================
CONFIG = {
    # Pilihan: 'resnet', 'cnn', 'lstm', 'cnn_lstm', 'transformer', 'attention_cnn'
    'MODEL_TYPE': 'lstm',  
    'EPOCHS': 100,
    'BATCH_SIZE': 32,
    'LR': 0.001,
    'SEED': 42,
    'DEVICE': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    'DATA_PATH': 'tcd_dataset.npz',
    'LABEL_PATH': 'sqi_labels.npz',
    'GEN_PATH': 'generator_AB.pth',
    'SAVE_DIR': './results'
}

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def normalize_segs(segments):
    """Min-Max Normalization ke [0, 1]"""
    norm = []
    for s in segments:
        min_val = np.min(s)
        max_val = np.max(s)
        if max_val > min_val:
            s_norm = (s - min_val) / (max_val - min_val)
            norm.append(s_norm)
        else:
            norm.append(np.zeros_like(s))
    return np.array(norm)

def evaluate_nn(model, dataloader, device):
    """Evaluasi Standard Neural Network (Softmax)"""
    model.eval()  # Set to eval mode
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1] 
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0
        
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return acc, auc, sens, spec, cm

def train_and_evaluate_scenario(scenario_name, X, y, device):
    print(f"\n{'='*15} SCENARIO: {scenario_name} ({CONFIG['MODEL_TYPE'].upper()}) {'='*15}")
    print(f"Data Shape: {X.shape}")
    
    if len(X) == 0:
        print("Data kosong. Skip.")
        return None

    # 1. Prepare Data
    tensor_x = torch.Tensor(X).unsqueeze(1) # (N, 1, 1024)
    tensor_y = torch.LongTensor(y)
    dataset = TensorDataset(tensor_x, tensor_y)
    
    # Split 80/20
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG['BATCH_SIZE'], shuffle=False)
    
    # 2. Init Model Universal
    model = UniversalTCDModel(
        model_type=CONFIG['MODEL_TYPE'], 
        input_length=1024, 
        num_classes=2
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['LR'])
    
    # 3. Training Loop
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    for epoch in range(CONFIG['EPOCHS']):
        # CRITICAL: Set model to training mode at start of each epoch
        # This is required for RNN-based models (LSTM, GRU, CNN_LSTM) with cuDNN
        model.train()
        
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Validasi - model.eval() dipanggil di dalam evaluate_nn()
        epoch_acc, _, _, _, _ = evaluate_nn(model, test_loader, device)
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{CONFIG['EPOCHS']} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {epoch_acc:.4f}")

    # 4. Load Best Weights & Evaluate NN
    model.load_state_dict(best_model_wts)
    acc, auc, sens, spec, cm = evaluate_nn(model, test_loader, device)
    
    print(f"\n[Neural Network Results]")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUC:      {auc:.4f}")
    print(f"  Sens:     {sens:.4f} | Spec: {spec:.4f}")
    
    # 5. Evaluate Hybrid SVM (Optional but Recommended)
    print(f"\n[Hybrid SVM Evaluation]")
    # Kita menggunakan fungsi helper yang sudah ada di classifier_model.py
    # Perlu loader penuh (bukan batch) atau batch loader juga bisa ditangani fungsi tersebut
    svm_clf = train_svm_on_model(model, train_loader, test_loader, device)
    
    # Note: Akurasi SVM dicetak di dalam fungsi train_svm_on_model
    # Kita kembalikan akurasi NN untuk plotting
    return {'acc': acc, 'auc': auc, 'sens': sens}

def restore_with_gan(segments, generator_path, device):
    if len(segments) == 0: return np.array([])
    
    print("Restoring segments with GAN...")
    G = Generator().to(device)
    try:
        G.load_state_dict(torch.load(generator_path, map_location=device))
    except:
        print("Generator weights not found.")
        return np.array([])
        
    G.eval()
    restored = []
    # Process in batches to save memory
    batch_size = 64
    t_segs = torch.Tensor(segments).to(device)
    
    with torch.no_grad():
        for i in range(0, len(segments), batch_size):
            batch = t_segs[i:i+batch_size]
            # [0,1] -> [-1,1]
            batch_gan = (batch * 2) - 1
            batch_gan = batch_gan.unsqueeze(1)
            
            fake = G(batch_gan)
            
            # [-1,1] -> [0,1]
            fake_norm = (fake.squeeze(1) + 1) / 2
            restored.append(fake_norm.cpu().numpy())
            
    return np.concatenate(restored)

def main():
    if not os.path.exists(CONFIG['SAVE_DIR']):
        os.makedirs(CONFIG['SAVE_DIR'])
    set_seed(CONFIG['SEED'])
    
    # Load Data
    if not os.path.exists(CONFIG['DATA_PATH']):
        print("Dataset missing.")
        return
        
    data = np.load(CONFIG['DATA_PATH'], allow_pickle=True)
    sqi = np.load(CONFIG['LABEL_PATH'], allow_pickle=True)
    
    h_segs, i_segs = data['healthy_valid'], data['icu_valid']
    h_q, i_q = sqi['healthy_quality_labels'], sqi['icu_quality_labels']
    
    h_y = np.zeros(len(h_segs))
    i_y = np.ones(len(i_segs))
    
    results_map = {}
    
    # --- SCENARIO 1: BASELINE ---
    X_base = normalize_segs(np.concatenate((h_segs, i_segs)))
    y_base = np.concatenate((h_y, i_y))
    results_map['Baseline'] = train_and_evaluate_scenario("Baseline", X_base, y_base, CONFIG['DEVICE'])
    
    # --- SCENARIO 2: SQA (GOOD ONLY) ---
    h_g_mask = h_q == 1
    i_g_mask = i_q == 1
    X_sqa = normalize_segs(np.concatenate((h_segs[h_g_mask], i_segs[i_g_mask])))
    y_sqa = np.concatenate((h_y[h_g_mask], i_y[i_g_mask]))
    results_map['SQA Good'] = train_and_evaluate_scenario("SQA Good Only", X_sqa, y_sqa, CONFIG['DEVICE'])
    
    # --- SCENARIO 3: SQA + GAN ---
    if os.path.exists(CONFIG['GEN_PATH']):
        # Ambil borderline (-1)
        h_bord = normalize_segs(h_segs[h_q == -1])
        i_bord = normalize_segs(i_segs[i_q == -1])
        
        # Restore
        h_rest = restore_with_gan(h_bord, CONFIG['GEN_PATH'], CONFIG['DEVICE'])
        i_rest = restore_with_gan(i_bord, CONFIG['GEN_PATH'], CONFIG['DEVICE'])
        
        # Gabung: Good Data + Restored Data
        parts_X = [X_sqa]
        parts_y = [y_sqa]
        
        if len(h_rest) > 0:
            parts_X.append(h_rest)
            parts_y.append(h_y[h_q == -1])
        if len(i_rest) > 0:
            parts_X.append(i_rest)
            parts_y.append(i_y[i_q == -1])
            
        X_gan = np.concatenate(parts_X)
        y_gan = np.concatenate(parts_y)
        
        results_map['SQA + GAN'] = train_and_evaluate_scenario("SQA + GAN", X_gan, y_gan, CONFIG['DEVICE'])
    
    # --- PLOTTING ---
    scenarios = list(results_map.keys())
    accuracies = [res['acc'] for res in results_map.values()]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(scenarios, accuracies, color=['gray', 'royalblue', 'mediumseagreen'])
    plt.title(f"Performance Comparison ({CONFIG['MODEL_TYPE'].upper()})")
    plt.ylabel("Accuracy (Neural Network)")
    plt.ylim(0, 1.05)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 4), ha='center', va='bottom', fontweight='bold')

    save_file = os.path.join(CONFIG['SAVE_DIR'], f"results_{CONFIG['MODEL_TYPE']}.png")
    plt.savefig(save_file)
    print(f"\nPlot saved to {save_file}")
    plt.show()

if __name__ == "__main__":
    main()