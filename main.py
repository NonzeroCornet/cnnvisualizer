# python3 main.py image.png

import numpy as np
from PIL import Image, ImageOps
import sys
import base64


imgName = sys.argv[1]


inputImage = Image.open(imgName)
inputImage = np.array(ImageOps.grayscale(inputImage.resize((256,int((256/inputImage.size[0])*inputImage.size[1])))))

kernel = np.array([
  [0, 0, -1, 0, 0],
  [0, -1, -2, -1, 0],
  [-1, -2, 16, -2, -1],
  [0, -1, -2, -1, 0],
  [0, 0, -1, 0, 0],
])


def convolution2d(image, kernel, bias):
  m, n = kernel.shape
  if (m == n):
    y, x = image.shape
    y = y - m + 1
    x = x - m + 1
    new_image = np.zeros((y, x))
    for i in range(y):
      for j in range(x):
        new_image[i][j] = np.sum(image[i:i + m, j:j + m] * kernel) + bias
  new_image[new_image < 0] = 0
  return new_image


def maxpooling2d(mat, KL=2):
  M, N = mat.shape

  MK = M // KL
  NL = N // KL
  return mat[:MK * KL, :NL * KL].reshape(MK, KL, NL, KL).max(axis=(1, 3))


outputMatrix1 = convolution2d(inputImage, kernel, -25)
outputMatrix1 = (outputMatrix1 / np.amax(outputMatrix1) * 255).astype(np.uint8)

outputMatrix2 = maxpooling2d(outputMatrix1).astype(np.uint8)

outputMatrix3 = []

outputMatrix4 = []

if len(outputMatrix2) < 7 or len(outputMatrix2[0]) < 7:
  outputMatrix3 = outputMatrix2
  outputMatrix4 = outputMatrix2
else:
  outputMatrix3 = convolution2d(outputMatrix2, kernel, -25)
  outputMatrix3 = (outputMatrix3 / np.amax(outputMatrix3) * 255).astype(np.uint8)
  outputMatrix4 = maxpooling2d(outputMatrix3, 8)

finalInputs = []

for i in range(len(outputMatrix4)):
  for j in range(len(outputMatrix4[0])):
    finalInputs.append(outputMatrix4[i][j])

Image.open(imgName).save("outputs/output1.png")

outputImage0 = Image.fromarray(inputImage, "L")
outputImage0.save("outputs/output2.png")

outputImage1 = Image.fromarray(outputMatrix1, "L")
outputImage1.save("outputs/output3.png")

outputImage2 = Image.fromarray(outputMatrix2, "L")
outputImage2.save("outputs/output4.png")

outputImage3 = Image.fromarray(outputMatrix3, "L")
outputImage3.save("outputs/output5.png")

outputImage4 = Image.fromarray(outputMatrix4.astype(np.uint8), "L")
outputImage4.save("outputs/output6.png")

baseImages = []

for i in range(1, 7):
  with open("./outputs/output"+str(i)+".png", "rb") as img_file:
      baseImages.append(base64.b64encode(img_file.read()).decode('utf-8'))

print("Outputs saved to outputs folder")
