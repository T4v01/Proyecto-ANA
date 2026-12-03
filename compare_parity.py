import csv
import sys

ref_path = sys.argv[1]
mod_path = sys.argv[2]

with open(ref_path) as f:
    ref_rows = list(csv.DictReader(f))

with open(mod_path) as f:
    mod_rows = list(csv.DictReader(f))

print(f"Referencia: {len(ref_rows)} filas")
print(f"Modular: {len(mod_rows)} filas")
print()

# Comparar fila a fila las columnas clave
key_cols = ["tarea", "mecanismo", "NRMSE_pre", "NRMSE_post", "tau_rec", "rho_after", "K_rec"]

mismatches = []
for i, (r_row, m_row) in enumerate(zip(ref_rows, mod_rows)):
    for col in key_cols:
        r_val = r_row[col]
        m_val = m_row[col]
        
        if col in ["NRMSE_pre", "NRMSE_post", "rho_after"]:
            # Comparar numéricamente con tolerancia
            r_num = float(r_val)
            m_num = float(m_val)
            if abs(r_num - m_num) > 1e-9:
                mismatches.append(f"Fila {i+1} ({r_row['tarea']}/{r_row['mecanismo']}): {col} difiere: {r_val} vs {m_val} (diff={abs(r_num-m_num):.2e})")
        else:
            # Comparar string
            if r_val != m_val:
                mismatches.append(f"Fila {i+1} ({r_row['tarea']}/{r_row['mecanismo']}): {col} difiere: {r_val} vs {m_val}")

if mismatches:
    print("DIFERENCIAS ENCONTRADAS:")
    for m in mismatches:
        print(f"  {m}")
else:
    print("PARIDAD PERFECTA: Todos los valores clave coinciden (NRMSE_pre, NRMSE_post, tau_rec, rho_after, K_rec)")

print()
print("Comparacion detallada de las primeras 6 filas (NARMA10):")
print(f"Mech   NRMSE_post (Ref)     NRMSE_post (Mod)     tau_rec  Match")
print("-" * 70)
for i in range(min(6, len(ref_rows))):
    r = ref_rows[i]
    m = mod_rows[i]
    match = "OK" if r['NRMSE_post'] == m['NRMSE_post'] and r['tau_rec'] == m['tau_rec'] else "DIFF"
    print(f"{r['mecanismo']:<6} {r['NRMSE_post']:<20} {m['NRMSE_post']:<20} {r['tau_rec']:>2}/{m['tau_rec']:<2} {match}")
