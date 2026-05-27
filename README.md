# GPU Specialization Capstone 
## AIM
To implement and compare CPU and GPU performance for image processing using a simple convolution operation in PyTorch.


## EQUIPMENTS REQUIRED
**Hardware:** PC with or without GPU (CUDA support optional)  
**Software:** Python 3.7+, Anaconda / Jupyter Notebook / Google Colab, PyTorch, torchvision, PIL library  


## RELATED THEORETICAL CONCEPT

This program demonstrates basic image processing using convolution and compares execution time on CPU and GPU.

## Key Concepts

### Image as Tensor
Images are converted into tensors using PyTorch, where pixel values are normalized between 0 and 1.

### Grayscale Conversion
RGB images are converted into grayscale by averaging channels:
Gray = (R + G + B) / 3

### Convolution Operation
Convolution extracts features from images using a kernel (filter) that slides over the image.

### Kernel (Filter)
A 3×3 averaging filter is used:
1/9 * [[1,1,1],
       [1,1,1],
       [1,1,1]]

### CPU vs GPU
- CPU: sequential processing  
- GPU: parallel processing (faster for matrix operations)

### Performance Measurement
Execution time is measured using Python time module.


## STEP 1: Import Required Libraries
Import torch, PIL, torchvision transforms, and time module.

## STEP 2: Load Image
Load input image and convert it to RGB format.

## STEP 3: Convert Image to Tensor
Transform image into tensor format using torchvision.

## STEP 4: Device Setup
Check GPU availability and define CPU and GPU devices.

## STEP 5: Define Kernel
Create a 3×3 averaging blur kernel.

## STEP 6: Define Convolution Function
Convert image to grayscale, apply convolution, and measure execution time.

## STEP 7: Run on CPU and GPU
Execute convolution separately on CPU and GPU (if available).

## STEP 8: Save Output Image
Convert tensor back to image and save output.


## ALGORITHM
1. Import required libraries  
2. Load input image  
3. Convert image to tensor  
4. Check GPU availability  
5. Define convolution kernel  
6. Convert image to grayscale  
7. Apply convolution on CPU  
8. Apply convolution on GPU (if available)  
9. Measure execution time  
10. Save output image  


## PROGRAM
```python
import torch
from PIL import Image
import torchvision.transforms as transforms
import time

## Load image
image_path = "input.jpg"
image = Image.open(image_path).convert("RGB")

transform = transforms.ToTensor()
img_tensor = transform(image).unsqueeze(0)

## Check GPU
device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_cpu = torch.device("cpu")

print("GPU Available:", torch.cuda.is_available())

## Kernel
kernel = torch.ones((3, 3)) / 9.0
kernel = kernel.view(1, 1, 3, 3)

kernel = kernel.to(device_gpu)

def run_conv(device):
    x = img_tensor.to(device)

    start = time.time()

    gray = x.mean(dim=1, keepdim=True)

    out = torch.nn.functional.conv2d(gray, kernel, padding=1)

    end = time.time()

    print(f"Time on {device}: {end - start:.6f} sec")

    return out

## CPU run
cpu_out = run_conv(device_cpu)

## GPU run (if available)
if torch.cuda.is_available():
    gpu_out = run_conv(device_gpu)

## Save output image
to_pil = transforms.ToPILImage()
result_img = to_pil(cpu_out.squeeze(0))

result_img.save("output.jpg")

print("Done! output.jpg saved.")

```

## Output

<img width="1301" height="652" alt="image" src="https://github.com/user-attachments/assets/8209b542-7a14-4132-aa4c-d6ef71eb961d" />


## Result
Thus, an image processing program using convolution was successfully implemented in PyTorch, and performance comparison between CPU and GPU was analyzed. The GPU showed significantly faster execution for convolution operations.
