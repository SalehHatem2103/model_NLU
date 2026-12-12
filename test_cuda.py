import torch
print('CUDA:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
print('Capability:', torch.cuda.get_device_capability(0))

# Test tensor creation with grad
x = torch.randn(10, 10, device='cuda', requires_grad=True)
y = torch.randn(10, 10, device='cuda', requires_grad=True)
print('Tensor creation: OK')

# Test matrix multiplication
z = torch.matmul(x, y)
print('MatMul: OK')

# Test backward pass
z.sum().backward()
print('Backward pass: OK')

# Test optimizer step
model = torch.nn.Linear(10, 5).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss = model(x).sum()
loss.backward()
opt.step()
print('Optimizer step: OK')

# Test checkpoint save/load
import tempfile
import os
with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
    torch.save(model.state_dict(), f.name)
    loaded = torch.load(f.name, map_location='cuda')
    model.load_state_dict(loaded)
    os.unlink(f.name)
print('Checkpoint save/load: OK')

print('All CUDA operations working!')