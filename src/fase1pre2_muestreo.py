import numpy as np
import os
import csv
from datasets import load_task
from esn_core import build_reservoir, run_reservoir, ridge_fit, rescale_spectral, ALPHA, BETA_RIDGE, N
from metrics import nrmse

os.makedirs('resultados/fase1pre2', exist_ok=True)

tasks = ['narma10', 'mackeyglass', 'lorenz']

# Task 1: Lorenz sampling investigation
print("Running Task 1: Lorenz sampling & persistence investigation...")
muestreo_rows = []

for task_name in tasks:
    data = load_task(task_name)
    inputs = data['inputs']
    targets = data['targets']
    
    d = np.load(f'datos/{task_name}_seed2026.npz', allow_pickle=True)
    meta = str(d['meta'])
    
    dt_val = 'N/A'
    submuestreo_val = 'N/A'
    for part in meta.split(';'):
        if 'dt=' in part:
            dt_val = part.split('=')[1]
        if 'submuestreo=' in part:
            submuestreo_val = part.split('=')[1]
            
    L = targets.shape[1] if len(targets.shape) > 1 else 1
    
    # Test set targets: indices 7000 to 10000 (train 2000-7000, test 7000-10000)
    Y_test = targets[7000:10000]
    Y_test_prev = targets[6999:9999]
    
    # Per channel std and persistence NRMSE
    std_test = np.std(Y_test, axis=0)
    
    # Persistence NRMSE per channel
    # nrmse expects (y_true, y_pred)
    nrmse_channels = []
    for c in range(L):
        err = nrmse(Y_test[:, c], Y_test_prev[:, c])
        nrmse_channels.append(err)
        
    # Pooled persistence NRMSE
    nrmse_pooled = nrmse(Y_test, Y_test_prev)
    
    # Mean absolute delta / std
    mean_abs_delta_div_std = np.mean(np.abs(Y_test - Y_test_prev), axis=0) / std_test
    
    muestreo_rows.append({
        'task': task_name,
        'inputs_shape': str(inputs.shape),
        'targets_shape': str(targets.shape),
        'dt': dt_val,
        'submuestreo': submuestreo_val,
        'L': L,
        'std_test_per_channel': str(std_test),
        'mean_abs_delta_div_std': str(mean_abs_delta_div_std),
        'persistence_nrmse_per_channel': str(nrmse_channels),
        'persistence_nrmse_pooled': f"{nrmse_pooled:.6f}"
    })
    print(f"Task {task_name}: dt={dt_val}, sub={submuestreo_val}, persistence pooled={nrmse_pooled:.6f}, per channel={nrmse_channels}")

muestreo_csv = 'resultados/fase1pre2/muestreo.csv'
with open(muestreo_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['task', 'inputs_shape', 'targets_shape', 'dt', 'submuestreo', 'L', 'std_test_per_channel', 'mean_abs_delta_div_std', 'persistence_nrmse_per_channel', 'persistence_nrmse_pooled'])
    writer.writeheader()
    for row in muestreo_rows:
        writer.writerow(row)

print(f"Saved {muestreo_csv}")
