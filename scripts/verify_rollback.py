import sys
sys.path.insert(0, '.')

# Test rollback by checking the MASSIVE path
from nlu_router import MASSIVE
print('Current MASSIVE path:', MASSIVE)
print('Expected (ARBERTv2):', 'ARBERTv2_C_inv_freq' in MASSIVE)

# Test rollback simulation
print()
print('Rollback would change line 11 in nlu_router.py from:')
print('  MASSIVE = str(ROOT / "models/ARBERTv2_C_inv_freq")')
print('to:')
print('  MASSIVE = str(ROOT / "models/massive_marbert_e8")')
print()
print('Both checkpoints exist:')
import os
print('  ARBERTv2_C_inv_freq:', os.path.exists('E:/code/python/sanad_ai/models/ARBERTv2_C_inv_freq'))
print('  massive_marbert_e8:', os.path.exists('E:/code/python/sanad_ai/models/massive_marbert_e8'))