# Convolutional Neural Network Example

A guide to building, training, and evaluating CNNs with Nanograd.

---

## Table of Contents

- [Overview](#overview)
- [Getting Started](#getting-started)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Training](#training)
- [Evaluation](#evaluation)
- [Model Persistence](#model-persistence)
- [Advanced Topics](#advanced-topics)
- [Troubleshooting](#troubleshooting)
- [API Reference](#api-reference)

---

## Overview

This example demonstrates a complete image classification pipeline using convolutional neural networks:

- Synthetic dataset with 4 distinct pattern classes
- Modern CNN architecture with batch normalization support
- Mini-batch training with gradient accumulation
- Comprehensive evaluation metrics and visualization
- Model save/load functionality

### Topics covered

- Building convolutional neural networks in Nanograd
- Batch processing for images
- Training with mini-batches and gradient descent
- Model evaluation and confusion matrix analysis
- Saving and loading trained models

### Prerequisites
```scheme
(import nanograd-autograd
        nanograd-layer
        nanograd-optimizer)
```

---

## Getting Started

### Quick Start
```scheme
;; Load and run the example
(load "cnn.scm")
(main)  ; Train on synthetic dataset (1000 samples, 20 epochs)

;; Or try a quick test
(quick-test)  ; Smaller dataset (500 samples), faster training
```

### Expected Output
```
========================================
Convolutional Neural Network Example
========================================

Generating dataset...
Training samples: 1000
Test samples: 200

Training for 20 epochs...
----------------------------------------
Epoch   1/20 - Loss: 1.386294 - Acc: 25.0
Epoch   5/20 - Loss: 0.824531 - Acc: 58.7 - Test Acc: 57.5
Epoch  10/20 - Loss: 0.412389 - Acc: 84.2 - Test Acc: 82.0
Epoch  15/20 - Loss: 0.287456 - Acc: 89.8 - Test Acc: 87.5
Epoch  20/20 - Loss: 0.234891 - Acc: 93.2 - Test Acc: 91.5

Test Accuracy: 91.5%
```

---

## Dataset

### Synthetic Pattern Recognition

The example generates 28×28 grayscale images with four distinct pattern classes:

| Class | Pattern | Description |
|-------|---------|-------------|
| 0 | Vertical Lines | 3-5 vertical lines at random positions |
| 1 | Horizontal Lines | 3-5 horizontal lines at random positions |
| 2 | Diagonal (\) | Top-left to bottom-right diagonal lines |
| 3 | Diagonal (/) | Top-right to bottom-left diagonal lines |

### Pattern Characteristics

Each image includes:
- Random noise (10% amplitude) for robustness
- Variable line width (+/- 1 pixel) for variety
- Random positioning to prevent overfitting
- Line thickness variation for realistic appearance

### Data Generation
```scheme
(define (generate-sample class)
  "Generate a sample image for given class"
  (case class
    ((0) (generate-vertical-lines))
    ((1) (generate-horizontal-lines))
    ((2) (generate-diagonal-lr))
    ((3) (generate-diagonal-rl))
    (else (error "Invalid class"))))

(define (generate-dataset n-per-class)
  "Generate balanced dataset with n samples per class"
  (let ((dataset '()))
    (do ((class 0 (+ class 1)))
        ((= class num-classes) (reverse (shuffle dataset)))
      (do ((i 0 (+ i 1)))
          ((= i n-per-class))
        (let ((img (generate-sample class)))
          (set! dataset (cons (cons img class) dataset)))))
    dataset))
```

### Usage
```scheme
;; Generate training and test sets
(define train-data (generate-dataset 250))  ; 1000 total (250 × 4)
(define test-data (generate-dataset 50))     ; 200 total (50 × 4)

;; Check class distribution
(printf "Training set class distribution:\n")
(let ((counts (make-vector num-classes 0)))
  (for-each
   (lambda (sample)
     (let ((class (cdr sample)))
       (vector-set! counts class (+ 1 (vector-ref counts class)))))
   train-data)
  (do ((i 0 (+ i 1)))
      ((= i num-classes))
    (printf "  Class ~A: ~A samples\n" i (vector-ref counts i))))
```

---

## Architecture

### Network Design

The CNN uses a classic architecture with progressive feature extraction:
```
Input (1, 28, 28)
    ↓
Conv1: 1→16 channels (3×3, stride=1, pad=1) + ReLU
    ↓ (16, 28, 28)
Conv2: 16→32 channels (3×3, stride=2, pad=1) + ReLU
    ↓ (32, 14, 14)
Conv3: 32→64 channels (3×3, stride=2, pad=1) + ReLU
    ↓ (64, 7, 7)
Flatten
    ↓ (3136)
Dense1: 3136 → 128 + ReLU
    ↓ (128)
Dense2: 128 → 4 (output classes)
    ↓ (4)
Softmax
```

### Implementation
```scheme
(define (build-cnn)
  "Build CNN model"
  (let* ((conv-layers
          (make-sequential
           (list
            (make-conv2d-layer 1 16 3 
                               stride: 1 
                               padding: 1
                               activation: (make-relu)
                               name: "Conv1")
            
            (make-conv2d-layer 16 32 3
                               stride: 2
                               padding: 1
                               activation: (make-relu)
                               name: "Conv2")
            
            (make-conv2d-layer 32 64 3
                               stride: 2
                               padding: 1
                               activation: (make-relu)
                               name: "Conv3"))
           name: "ConvLayers"))
         
         (dense-layers
          (make-sequential
           (list
            (make-dense-layer (* 64 7 7) 128
                              activation: (make-relu)
                              name: "FC1")
            
            (make-dense-layer 128 4
                              activation: (make-identity)
                              name: "Output"))
           name: "DenseLayers")))
    
    (list conv-layers dense-layers)))
```

### Layer-by-Layer Breakdown

#### Conv1: Feature Detection (1→16)
- **Input**: 1×28×28 (grayscale image)
- **Output**: 16×28×28
- **Purpose**: Detect low-level features (edges, corners, textures)
- **Parameters**: 
  - Kernel: 3×3
  - Stride: 1 (no downsampling)
  - Padding: 1 (preserve spatial dimensions)
  - Weights: (16, 1, 3, 3) = 144 parameters
  - Biases: 16 parameters
  - Total 160 parameters

#### Conv2: Feature Composition (16→32)
- **Input**: 16×28×28
- **Output**: 32×14×14
- **Purpose**: Combine low-level features into mid-level patterns
- **Parameters**:
  - Kernel: 3×3
  - Stride: 2 (downsample by 2×)
  - Padding: 1 (maintain feature quality)
  - Weights: (32, 16, 3, 3) = 4,608 parameters
  - Biases: 32 parameters
  - **Total**: 4,640 parameters

#### Conv3: High-Level Features (32→64)
- **Input**: 32×14×14
- **Output**: 64×7×7
- **Purpose**: Extract high-level semantic features
- **Parameters**:
  - Kernel: 3×3
  - Stride: 2 (downsample by 2×)
  - Padding: 1
  - Weights: (64, 32, 3, 3) = 18,432 parameters
  - Biases: 64 parameters
  - **Total**: 18,496 parameters

#### Flatten: Reshape (64×7×7 → 3136)
- Converts 3D feature maps to 1D vector
- **No parameters** (just reshaping)
- Required transition from conv to dense layers

#### FC1: Feature Integration (3136→128)
- **Input**: 3,136 features
- **Output**: 128 abstract features
- **Purpose**: Integrate spatial features into abstract representations
- **Parameters**:
  - Weights: 3,136 × 128 = 401,408
  - Biases: 128
  - **Total**: 401,536 parameters
  - **Activation**: ReLU

#### Output Layer (128→4)
- **Input**: 128 features
- **Output**: 4 class logits
- **Purpose**: Class probability logits
- **Parameters**:
  - Weights: 128 × 4 = 512
  - Biases: 4
  - **Total**: 516 parameters
  - **Activation**: Identity (logits for softmax)

### Parameter Count Summary

| Layer | Parameters | Percentage |
|-------|-----------|-----------|
| Conv1 | 160 | 0.04% |
| Conv2 | 4,640 | 1.09% |
| Conv3 | 18,496 | 4.35% |
| FC1 | 401,536 | 94.45% |
| Output | 516 | 0.12% |
| **Total** | **425,348** | **100%** |


### Design Rationale

#### Progressive Feature Hierarchy
- Conv1: Edges, corners, basic textures
- Conv2: Line segments, simple patterns
- Conv3: Complete shapes, complex structures

#### Spatial Reduction
- 28×28 → 14×14 → 7×7
- Reduces computation while preserving information
- Uses stride instead of pooling (modern approach)

#### Channel Expansion
- 1 → 16 → 32 → 64
- More channels = more diverse feature detectors
- Compensates for spatial reduction

#### Small Kernels
- 3×3 kernels throughout (VGG-style)
- Efficient and proven effective
- Stack multiple layers for larger receptive fields

### Forward Pass

#### Single Image
```scheme
(define (forward-cnn model x)
  "Forward pass through CNN with explicit flattening"
  (let ((conv-layers (car model))
        (dense-layers (cadr model)))
    (let* ((conv-out (forward conv-layers x))      ; (64, 7, 7)
           (flat (flatten-tensor conv-out))        ; (3136)
           (logits (forward dense-layers flat)))   ; (4)
      logits)))
```

#### Batch Processing
```scheme
;; Input: (N, 1, 28, 28)
(define batch-images (stack-images batch))

;; Conv layers: (N, 1, 28, 28) → (N, 64, 7, 7)
(define conv-out (forward conv-layers batch-images))

;; Flatten: (N, 64, 7, 7) → (N, 3136)
(define batch-shape (tensor-shape conv-out))
(define N (car batch-shape))
(define flattened-size (apply * (cdr batch-shape)))
(define flat (reshape conv-out (list N flattened-size)))

;; Dense: (N, 3136) → (N, 4)
(define logits (forward dense-layers flat))

;; Softmax: (N, 4) → (N, 4) [probabilities]
(define probs (softmax logits axis: -1))
```

---

## Training

### Training Pipeline

#### Complete Training Loop
```scheme
(define (train-epoch-batched model optimizer train-data 
                             #!key (batch-size 32))
  "Train for one epoch with true batch processing"
  (let ((total-loss 0.0)
        (correct 0)
        (n (length train-data))
        (conv-layers (car model))
        (dense-layers (cadr model))
        (batches (split-into-batches train-data batch-size)))
    
    (for-each
     (lambda (batch)
       (let* ((actual-batch-size (length batch))
              
              ;; Stack batch into tensors
              (batch-images (stack-images batch))
              (batch-targets (stack-targets batch))
              
              ;; Forward pass
              (conv-out (forward conv-layers batch-images))
              (batch-shape (tensor-shape conv-out))
              (N (car batch-shape))
              (flattened-size (apply * (cdr batch-shape)))
              (flat (reshape conv-out (list N flattened-size)))
              (logits (forward dense-layers flat))
              (probs (softmax logits axis: -1))
              
              ;; Loss computation
              (loss (cross-entropy-loss probs batch-targets 
                                        reduction: 'mean
                                        from-logits: #f)))
         
         ;; Accumulate metrics
         (set! total-loss (+ total-loss 
                            (* (f32vector-ref (tensor-data loss) 0)
                               actual-batch-size)))
         
         ;; Count correct predictions
         (let ((logits-data (tensor-data logits)))
           (do ((i 0 (+ i 1)))
               ((= i actual-batch-size))
             (let* ((offset (* i num-classes))
                    (pred-class (argmax-offset logits-data offset num-classes))
                    (true-class (inexact->exact 
                                (f32vector-ref (tensor-data batch-targets) i))))
               (when (= pred-class true-class)
                 (set! correct (+ correct 1))))))
         
         ;; Backward pass
         (backward! loss)
         
         ;; Optimizer step
         (step! optimizer)
         
         ;; Zero gradients
         (zero-grad-layer! conv-layers)
         (zero-grad-layer! dense-layers)))
     batches)
    
    (values (/ total-loss n) (/ correct n))))
```

### Loss Function

#### Cross-Entropy Loss

For multi-class classification:
```
L = -∑ y_true * log(y_pred)
```

With softmax probabilities:
```scheme
(define probs (softmax logits axis: -1))
(define loss (cross-entropy-loss probs targets 
                                  reduction: 'mean
                                  from-logits: #f))
```

Direct from logits (numerically stable):
```scheme
(define loss (cross-entropy-loss logits targets 
                                  reduction: 'mean
                                  from-logits: #t))
```

#### Loss Reduction

- `reduction: 'mean`: Average loss over batch (default)
  - Stable gradients
  - Loss magnitude independent of batch size
  - **Recommended** for most cases

- `reduction: 'sum`: Sum loss over batch
  - Loss proportional to batch size
  - Use when you want batch-size-dependent updates

### Optimization

#### Adam Optimizer
```scheme
(define optimizer 
  (make-adam (append (parameters conv-layers)
                     (parameters dense-layers))
             learning-rate: 0.001
             beta1: 0.9
             beta2: 0.999
             epsilon: 1e-8
             weight-decay: 0.0001))
```

Parameter Guide:
- `learning-rate`: Step size for updates
  - Start: **0.001** (good default)
  - Too high → unstable training, oscillating loss
  - Too low → very slow training
  
- `beta1`, `beta2`: Momentum parameters (usually keep at defaults)
  - `beta1` (0.9): First moment (gradient) momentum
  - `beta2` (0.999): Second moment (squared gradient) momentum
  
- `weight-decay`: L2 regularization
  - **0.0001** prevents overfitting
  - Increase if overfitting (0.001)
  - Decrease if underfitting (0.00001)

#### Learning Rate Schedule

**Step Decay** (recommended):
```scheme
(when (= (modulo epoch 10) 0)
  (let ((new-lr (* (get-learning-rate optimizer) 0.5)))
    (set-learning-rate! optimizer new-lr)
    (printf "Learning rate decreased to ~A\n" new-lr)))
```

Reduces learning rate by half every 10 epochs.

Alternative Schedules:
```scheme
;; Exponential decay
(define (exponential-decay initial-lr epoch decay-rate)
  (* initial-lr (expt decay-rate epoch)))

;; Usage:
(set-learning-rate! optimizer 
  (exponential-decay 0.001 epoch 0.95))

;; Cosine annealing
(define (cosine-annealing initial-lr epoch max-epochs)
  (* 0.5 initial-lr 
     (+ 1.0 (cos (* 3.14159265359 (/ epoch max-epochs))))))

;; Step schedule (piecewise constant)
(define (step-schedule initial-lr epoch)
  (cond
   ((< epoch 30) initial-lr)
   ((< epoch 60) (* initial-lr 0.1))
   (else (* initial-lr 0.01))))
```

### Batch Processing

#### Why Use Batches?

1. Computational Efficiency
   - Process multiple images in parallel
   - Better BLAS/GPU utilization
   - Faster overall training

2. Gradient Stability
   - Batch gradient = average of individual gradients
   - Reduces noise in parameter updates
   - More stable convergence

3. Memory Efficiency
   - Process dataset in manageable chunks
   - Don't need entire dataset in memory

#### Batch Size Selection

| Batch Size | Pros | Cons | Use When |
|-----------|------|------|----------|
| 1 (SGD) | Memory efficient, escapes local minima | Very noisy, slow | Large models, limited memory |
| 8-16 | Good for small datasets | - | <1000 samples |
| 32-64 | Good balance | - | **General purpose** |
| 128-256 | Stable gradients, fast | Memory intensive | Small models, ample memory |
| >512 | Very stable | May generalize poorly | Large-scale training |

Recommendation: Start with 32, increase if memory allows.

#### Stacking Batches
```scheme
(define (stack-images batch)
  "Stack batch of images into 4D tensor (N, C, H, W)"
  (let* ((batch-size (length batch))
         (C num-channels)
         (H image-size)
         (W image-size)
         (batched-data (make-f32vector (* batch-size C H W) 0.0)))
    
    (do ((i 0 (+ i 1)))
        ((= i batch-size))
      (let ((img-data (car (list-ref batch i)))
            (offset (* i C H W)))
        (do ((j 0 (+ j 1)))
            ((= j (* C H W)))
          (f32vector-set! batched-data (+ offset j)
                         (f32vector-ref img-data j)))))
    
    (make-tensor32 batched-data 
                   (list batch-size C H W)
                   requires-grad?: #f)))

(define (stack-targets batch)
  "Stack batch targets into 1D tensor (N,) with class indices"
  (let* ((batch-size (length batch))
         (target-data (make-f32vector batch-size 0.0)))
    
    (do ((i 0 (+ i 1)))
        ((= i batch-size))
      (f32vector-set! target-data i 
                     (exact->inexact (cdr (list-ref batch i)))))
    
    (make-tensor32 target-data (list batch-size))))
```

### Training Strategies

#### Standard Training
```scheme
(define (main)
  ;; Generate data
  (define train-data (generate-dataset 250))  ; 1000 samples
  (define test-data (generate-dataset 50))    ; 200 samples
  
  ;; Build model
  (define model (build-cnn))
  (define conv-layers (car model))
  (define dense-layers (cadr model))
  
  (define optimizer 
    (make-adam (append (parameters conv-layers)
                       (parameters dense-layers))
               learning-rate: 0.001
               weight-decay: 0.0001))
  
  ;; Train
  (do ((epoch 1 (+ epoch 1)))
      ((> epoch 20))
    (let-values (((loss acc) 
                  (train-epoch-batched model optimizer train-data
                                       batch-size: 32)))
      (printf "Epoch ~A/20 - Loss: ~A - Acc: ~A\n" 
              epoch loss (* 100.0 acc)))))
```

#### With Validation
```scheme
(do ((epoch 1 (+ epoch 1)))
    ((> epoch 100))
  
  ;; Training
  (let-values (((train-loss train-acc)
                (train-epoch-batched model optimizer train-data)))
    (printf "Epoch ~3d/100 - Loss: ~A - Acc: ~A" 
            epoch train-loss (* 100.0 train-acc))
    
    ;; Validation every 5 epochs
    (when (= (modulo epoch 5) 0)
      (let-values (((val-acc confusion)
                    (evaluate-batched model val-data)))
        (printf " - Val Acc: ~A" (* 100.0 val-acc))))
    
    (printf "\n")))
```

#### With Early Stopping
```scheme
(define best-val-acc 0.0)
(define patience 10)
(define no-improve-count 0)

(do ((epoch 1 (+ epoch 1)))
    ((or (> epoch 100) (> no-improve-count patience)))
  
  (let-values (((train-loss train-acc)
                (train-epoch-batched model optimizer train-data)))
    
    (when (= (modulo epoch 5) 0)
      (let-values (((val-acc _) (evaluate-batched model val-data)))
        (if (> val-acc best-val-acc)
            (begin
              (set! best-val-acc val-acc)
              (set! no-improve-count 0)
              (printf "  New best! Saving checkpoint...\n")
              (save-checkpoint model optimizer epoch train-loss 
                               train-acc "best-model.ngrd"))
            (begin
              (set! no-improve-count (+ no-improve-count 1))
              (when (= no-improve-count patience)
                (printf "  Early stopping triggered.\n"))))))))
```

### Monitoring Training

#### Key Metrics

1. Training Loss
   - Should decrease steadily
   - Oscillations normal with small batches
   - Sharp increases indicate problems

2. Training Accuracy
   - Should increase steadily
   - Will plateau near 100% if overfitting

3. Validation/Test Accuracy
   - **Most important metric**
   - Should track training accuracy
   - Large gap indicates overfitting

#### Typical Training Curves

Healthy Training:
```
Epoch   1: Loss=1.386, Train=25.0%, Test=24.5%
Epoch  10: Loss=0.524, Train=78.3%, Test=76.8%
Epoch  20: Loss=0.234, Train=91.2%, Test=89.7%
Epoch  50: Loss=0.087, Train=96.5%, Test=94.3%
```

Overfitting (needs regularization):
```
Epoch   1: Loss=1.386, Train=25.0%, Test=24.5%
Epoch  10: Loss=0.524, Train=78.3%, Test=76.8%
Epoch  20: Loss=0.234, Train=91.2%, Test=85.2%  (Gap widening)
Epoch  50: Loss=0.012, Train=99.8%, Test=86.1%  (Severe overfit)
```

Solutions:
- Increase weight decay
- Add dropout
- Use data augmentation
- Reduce model capacity

Underfitting (needs more capacity):
```
Epoch   1: Loss=1.386, Train=25.0%, Test=24.5%
Epoch  10: Loss=0.924, Train=48.2%, Test=47.5%  (Too slow)
Epoch  20: Loss=0.812, Train=52.7%, Test=51.9%  (Plateau)
Epoch  50: Loss=0.756, Train=55.3%, Test=54.8%  (Not improving)
```

Solutions:
- Increase model capacity (more channels/layers)
- Increase learning rate
- Train longer
- Check data quality

---

## Evaluation

### Batch Evaluation
```scheme
(define (evaluate-batched model test-data #!key (batch-size 64))
  "Evaluate model on test data using batched forward passes"
  (let ((correct 0)
        (total (length test-data))
        (confusion (make-vector (* num-classes num-classes) 0))
        (conv-layers (car model))
        (dense-layers (cadr model))
        (batches (split-into-batches test-data batch-size)))
    
    (for-each
     (lambda (batch)
       (let* ((actual-batch-size (length batch))
              (batch-images (stack-images batch))
              (batch-targets (stack-targets batch))
              
              ;; Disable gradients for evaluation
              (batch-images-no-grad 
               (make-tensor32 (tensor-data batch-images)
                             (tensor-shape batch-images)
                             requires-grad?: #f))
              
              ;; Forward pass
              (conv-out (forward conv-layers batch-images-no-grad))
              (batch-shape (tensor-shape conv-out))
              (N (car batch-shape))
              (flattened-size (apply * (cdr batch-shape)))
              (flat (reshape conv-out (list N flattened-size)))
              (logits (forward dense-layers flat))
              (logits-data (tensor-data logits)))
         
         ;; Process predictions
         (do ((i 0 (+ i 1)))
             ((= i actual-batch-size))
           (let* ((offset (* i num-classes))
                  (pred-class (argmax-offset logits-data offset num-classes))
                  (true-class (inexact->exact 
                              (f32vector-ref (tensor-data batch-targets) i))))
             
             (when (= pred-class true-class)
               (set! correct (+ correct 1)))
             
             ;; Update confusion matrix
             (let ((idx (+ (* true-class num-classes) pred-class)))
               (vector-set! confusion idx 
                          (+ 1 (vector-ref confusion idx))))))))
     batches)
    
    (values (/ correct total) confusion)))
```

### Confusion Matrix
```scheme
(define (print-confusion-matrix confusion)
  "Pretty print confusion matrix"
  (printf "\nConfusion Matrix:\n")
  (printf "         ")
  (do ((i 0 (+ i 1)))
      ((= i num-classes))
    (printf "Pred-~A  " i))
  (printf "\n")
  
  (do ((true-class 0 (+ true-class 1)))
      ((= true-class num-classes))
    (printf "True-~A  " true-class)
    (do ((pred-class 0 (+ pred-class 1)))
        ((= pred-class num-classes))
      (let ((idx (+ (* true-class num-classes) pred-class)))
        (printf "~5d   " (vector-ref confusion idx))))
    (printf "\n")))
```

Example output:
```
Confusion Matrix:
         Pred-0  Pred-1  Pred-2  Pred-3  
True-0      47       1       2       0   
True-1       0      49       0       1   
True-2       1       0      48       1   
True-3       0       2       1      47   
```

### Per-Class Metrics
```scheme
(define (compute-per-class-metrics confusion)
  "Compute precision, recall, F1 for each class"
  (do ((class 0 (+ class 1)))
      ((= i num-classes))
    (let ((tp 0)  ; True positives
          (fp 0)  ; False positives
          (fn 0)) ; False negatives
      
      ;; Count TP, FP, FN
      (do ((i 0 (+ i 1)))
          ((= i num-classes))
        (do ((j 0 (+ j 1)))
            ((= j num-classes))
          (let ((idx (+ (* i num-classes) j))
                (count (vector-ref confusion idx)))
            (cond
             ((and (= i class) (= j class))
              (set! tp (+ tp count)))
             ((= j class)
              (set! fp (+ fp count)))
             ((= i class)
              (set! fn (+ fn count)))))))
      
      (let* ((precision (if (> (+ tp fp) 0)
                           (/ tp (+ tp fp))
                           0.0))
             (recall (if (> (+ tp fn) 0)
                        (/ tp (+ tp fn))
                        0.0))
             (f1 (if (> (+ precision recall) 0)
                    (/ (* 2 precision recall)
                       (+ precision recall))
                    0.0)))
        
        (printf "Class ~A: Precision=~A Recall=~A F1=~A\n"
                class precision recall f1)))))
```

## Model Persistence

### Saving Models
```scheme
(define (save-cnn-model model filepath)
  "Save CNN model to file"
  (let ((conv-layers (car model))
        (dense-layers (cadr model)))
    
    (printf "Saving model to ~A...\n" filepath)
    
    ;; Create a proper sequential model
    (let ((full-model (make-sequential 
                       (list conv-layers dense-layers)
                       name: "CNN-Model")))
      
      (save-model full-model filepath)
      
      (printf "Model saved successfully!\n")
      (printf "  Conv layers parameters: ~A\n" 
              (length (parameters conv-layers)))
      (printf "  Dense layers parameters: ~A\n" 
              (length (parameters dense-layers))))))
```

### Loading Models
```scheme
(define (load-cnn-model filepath)
  "Load CNN model from file"
  (printf "Loading model from ~A...\n" filepath)
  
  (let ((full-model (load-model filepath)))
    (printf "Model loaded successfully!\n")
    
    ;; Extract conv and dense layers for compatibility
    (list full-model #f #f)))
```

### Checkpointing

#### Save with Metadata
```scheme
(define (save-checkpoint model optimizer epoch train-loss train-acc filepath)
  "Save training checkpoint including metrics"
  (printf "\nSaving checkpoint at epoch ~A...\n" epoch)
  (save-cnn-model model filepath)
  
  ;; Save metadata
  (let ((metadata-file (string-append filepath ".meta")))
    (with-output-to-file metadata-file
      (lambda ()
        (printf "epoch: ~A\n" epoch)
        (printf "train-loss: ~A\n" train-loss)
        (printf "train-acc: ~A\n" train-acc)
        (printf "timestamp: ~A\n" (current-seconds)))))
  
  (printf "Checkpoint saved!\n"))
```

#### Load with Metadata
```scheme
(define (load-checkpoint filepath)
  "Load training checkpoint with metadata"
  (printf "Loading checkpoint from ~A...\n" filepath)
  
  (let ((model (load-cnn-model filepath))
        (metadata-file (string-append filepath ".meta")))
    
    ;; Load metadata if exists
    (let ((metadata 
           (if (file-exists? metadata-file)
               (with-input-from-file metadata-file
                 (lambda ()
                   (let ((lines '()))
                     (let loop ((line (read-line)))
                       (unless (eof-object? line)
                         (set! lines (cons line lines))
                         (loop (read-line))))
                     (reverse lines))))
               '())))
      
      (when (not (null? metadata))
        (printf "\nCheckpoint metadata:\n")
        (for-each (lambda (line) (printf "  ~A\n" line)) metadata))
      
      (values model metadata))))
```

#### Resume Training
```scheme
;; Load checkpoint
(define-values (model metadata) (load-checkpoint "checkpoint.ngrd"))

;; Parse metadata
(define (parse-metadata-value metadata key)
  (let ((line (find (lambda (l) (string-prefix? key l)) metadata)))
    (if line
        (string->number (substring line (+ 1 (string-length key))))
        0)))

(define start-epoch (parse-metadata-value metadata "epoch"))

;; Continue training
(do ((epoch (+ start-epoch 1) (+ epoch 1)))
    ((> epoch 100))
  ;; Train...
  )
```

---

## Advanced Topics

### Data Augmentation

#### Implementation
```scheme
(define (augment-image img-data)
  "Apply random augmentations to image"
  (let ((aug-img (make-f32vector (f32vector-length img-data))))
    
    ;; Copy original
    (do ((i 0 (+ i 1)))
        ((= i (f32vector-length img-data)))
      (f32vector-set! aug-img i (f32vector-ref img-data i)))
    
    ;; Random horizontal flip (50% chance)
    (when (< (pseudo-random-real) 0.5)
      (do ((y 0 (+ y 1)))
          ((= y image-size))
        (do ((x 0 (+ x 1)))
            ((< x (quotient image-size 2)))
          (let ((idx1 (+ (* y image-size) x))
                (idx2 (+ (* y image-size) (- image-size 1 x)))
                (tmp (f32vector-ref aug-img idx1)))
            (f32vector-set! aug-img idx1 (f32vector-ref aug-img idx2))
            (f32vector-set! aug-img idx2 tmp)))))
    
    ;; Random brightness adjustment (±20%)
    (let ((brightness-delta (* 0.2 (- (pseudo-random-real) 0.5))))
      (do ((i 0 (+ i 1)))
          ((= i (f32vector-length aug-img)))
        (f32vector-set! aug-img i
                        (max 0.0 
                             (min 1.0 
                                  (+ (f32vector-ref aug-img i) 
                                     brightness-delta))))))
    
    aug-img))
```

#### When to Use

Use augmentation when:
- Small datasets (<1000 samples per class)
- Model is overfitting
- Want to improve generalization

Don't use when:
- Already large dataset (>10k samples)
- Augmentation changes semantic meaning

### Batch Normalization

#### Adding Batch Norm
```scheme
(define (build-cnn-with-batchnorm)
  (make-sequential
   (list
    (make-conv2d-layer 1 16 3 stride: 1 padding: 1
                       activation: (make-identity))
    (make-batch-norm-2d 16)
    (make-relu)
    
    (make-conv2d-layer 16 32 3 stride: 2 padding: 1
                       activation: (make-identity))
    (make-batch-norm-2d 32)
    (make-relu)
    
    (make-conv2d-layer 32 64 3 stride: 2 padding: 1
                       activation: (make-identity))
    (make-batch-norm-2d 64)
    (make-relu)
    
    (make-flatten)
    
    (make-dense-layer (* 64 7 7) 128
                      activation: (make-relu))
    (make-dense-layer 128 4
                      activation: (make-identity)))
   name: "CNN-BN"))
```

Benefits:
- Faster training
- Higher learning rates possible
- Reduces internal covariate shift
- Acts as regularization

Note: Set training mode properly:
```scheme
;; Training
(set-training-mode! model #t)
(train-epoch model ...)

;; Evaluation
(set-eval-mode! model)
(evaluate model ...)
```

### Deeper Architectures

#### ResNet-Style
```scheme
(define (build-deeper-cnn)
  (make-sequential
   (list
    ;; Block 1
    (make-conv2d-layer 1 32 3 stride: 1 padding: 1
                       activation: (make-relu))
    (make-conv2d-layer 32 32 3 stride: 1 padding: 1
                       activation: (make-relu))
    
    ;; Block 2 (downsample)
    (make-conv2d-layer 32 64 3 stride: 2 padding: 1
                       activation: (make-relu))
    (make-conv2d-layer 64 64 3 stride: 1 padding: 1
                       activation: (make-relu))
    
    ;; Block 3 (downsample)
    (make-conv2d-layer 64 128 3 stride: 2 padding: 1
                       activation: (make-relu))
    (make-conv2d-layer 128 128 3 stride: 1 padding: 1
                       activation: (make-relu))
    
    ;; Classifier
    (make-flatten)
    (make-dense-layer (* 128 7 7) 256
                      activation: (make-relu))
    (make-dense-layer 256 4
                      activation: (make-identity)))
   name: "DeeperCNN"))
```

---

## Troubleshooting

### Loss Not Decreasing

Symptoms:
- Loss stays constant or increases
- Accuracy stuck at random chance (25%)

**Possible causes and solutions**:

1. Learning rate too high
```scheme
   ;; Reduce by 10×
   (set-learning-rate! optimizer 0.0001)  ; was 0.001
```

2. Learning rate too low
```scheme
   ;; Increase by 10×
   (set-learning-rate! optimizer 0.01)  ; was 0.001
```

3. Gradient flow broken
```scheme
   ;; Check gradients
   (train-epoch-batched model optimizer train-data
                        gradient-diagnostics: #t)
```

4. Bad batch size
```scheme
   ;; Try different batch sizes
   (train-epoch-batched model optimizer train-data
                        batch-size: 16)  ; was 32
```

### Loss Exploding (NaN)

Symptoms:
- Loss becomes NaN or inf
- Sudden spike in loss value

Solutions:

1. Reduce learning rate immediately
```scheme
   (set-learning-rate! optimizer 0.0001)
```

2. Add gradient clipping
```scheme
   (define optimizer 
     (make-adam params 
                learning-rate: 0.001
                clip-value: 1.0))  ; Clip gradients to [-1, 1]
```

3. Check for numerical issues
```scheme
   ;; Use numerically stable cross-entropy
   (define loss (cross-entropy-loss logits targets 
                                     from-logits: #t))
```

### Accuracy Not Improving

Symptoms:
- Loss decreases but accuracy stays low
- Training seems to work but no learning

Possible causes:

1. Network too small
```scheme
   ;; Add more capacity
   (build-cnn-with-more-channels)  ; 1→32→64→128 instead of 1→16→32→64
```

2. Need more epochs
```scheme
   (do ((epoch 1 (+ epoch 1)))
       ((> epoch 50))  ; was 20
     ...)
```

3. Data issues
```scheme
   ;; Verify data quality
   (check-class-distribution train-data)
   (visualize-samples train-data)
```

### Overfitting

**Symptoms**:
- Training accuracy high (>95%)
- Test accuracy much lower (<85%)
- Large gap between train and test

Solutions:

1. Increase weight decay
```scheme
   (make-adam params 
              learning-rate: 0.001
              weight-decay: 0.001)  ; was 0.0001
```

2. Add dropout (requires implementation)
```scheme
   (make-dropout rate: 0.5)
```

3. Use data augmentation
```scheme
   (train-with-augmentation model optimizer train-data)
```

4. Reduce model capacity
```scheme
   ;; Use fewer channels
   (build-smaller-cnn)  ; 1→8→16→32 instead of 1→16→32→64
```

### Slow Training

Solutions:

1. Increase batch size
```scheme
   (train-epoch-batched model optimizer train-data
                        batch-size: 64)  ; was 32
```

2. Use simpler model
```scheme
   (build-cnn-shallow)  ; 2 conv layers instead of 3
```

3. Profile code
```scheme
   (time (train-epoch-batched model optimizer train-data))
```

---

## API Reference

### Model Construction
```scheme
(build-cnn) → model
;; Returns: (conv-layers dense-layers conv-layers-internal)

(make-conv2d-layer in-channels out-channels kernel-size 
                   #!key stride padding activation name) → layer

(make-dense-layer input-size output-size
                  #!key activation name) → layer

(make-sequential layers #!key name) → model
```

### Training
```scheme
(train-epoch-batched model optimizer train-data 
                     #!key batch-size gradient-diagnostics) → (values loss accuracy)

(make-adam parameters #!key learning-rate beta1 beta2 epsilon weight-decay clip-value) → optimizer

(step! optimizer) → void
(set-learning-rate! optimizer new-lr) → void
(get-learning-rate optimizer) → float
```

### Evaluation
```scheme
(evaluate-batched model test-data #!key batch-size) → (values accuracy confusion-matrix)

(print-confusion-matrix confusion) → void
```

### Data Handling
```scheme
(generate-dataset n-per-class) → dataset
;; Returns: list of (image-data . class) pairs

(stack-images batch) → tensor
;; Returns: 4D tensor (N, C, H, W)

(stack-targets batch) → tensor
;; Returns: 1D tensor (N,) with class indices

(shuffle dataset) → dataset
```

### Model Persistence
```scheme
(save-cnn-model model filepath) → void
(load-cnn-model filepath) → model

(save-checkpoint model optimizer epoch train-loss train-acc filepath) → void
(load-checkpoint filepath) → (values model metadata)
```

### Utilities
```scheme
(forward-cnn model input) → logits
;; Handles flatten automatically

(argmax vector) → index
(argmax-offset vector offset length) → index
```

---

## Examples

### Basic Training
```scheme
(load "cnn.scm")

;; Generate data
(define train-data (generate-dataset 250))
(define test-data (generate-dataset 50))

;; Build and train
(define model (build-cnn))
(define optimizer (make-adam (append (parameters (car model))
                                     (parameters (cadr model)))
                             learning-rate: 0.001))

;; Train for 20 epochs
(do ((epoch 1 (+ epoch 1)))
    ((> epoch 20))
  (let-values (((loss acc) (train-epoch-batched model optimizer train-data)))
    (printf "Epoch ~A - Loss: ~A - Acc: ~A\n" epoch loss acc)))

;; Evaluate
(let-values (((acc confusion) (evaluate-batched model test-data)))
  (printf "Test Accuracy: ~A\n" (* 100 acc))
  (print-confusion-matrix confusion))
```

### With Early Stopping and Checkpointing
```scheme
(define best-acc 0.0)
(define patience 10)
(define no-improve 0)

(do ((epoch 1 (+ epoch 1)))
    ((or (> epoch 100) (> no-improve patience)))
  
  (let-values (((loss acc) (train-epoch-batched model optimizer train-data)))
    (printf "Epoch ~A - Loss: ~A - Acc: ~A" epoch loss acc)
    
    (when (= (modulo epoch 5) 0)
      (let-values (((test-acc _) (evaluate-batched model test-data)))
        (printf " - Test: ~A" test-acc)
        
        (if (> test-acc best-acc)
            (begin
              (set! best-acc test-acc)
              (set! no-improve 0)
              (save-checkpoint model optimizer epoch loss acc "best.ngrd"))
            (set! no-improve (+ no-improve 1)))))
    
    (printf "\n")))
```

---

## Performance Tips

1. Use larger batches if memory allows (32-64)
2. Enable batch normalization for deeper networks
3. Use data augmentation for small datasets
4. Monitor validation to prevent overfitting
5. Save checkpoints regularly
6. Use learning rate scheduling for better convergence

---

## Further Reading

- **Convolutional Neural Networks**: [CS231n Stanford](http://cs231n.stanford.edu/)
- **Batch Normalization**: Ioffe & Szegedy, 2015
- **Adam Optimizer**: Kingma & Ba, 2014
- **Data Augmentation**: Shorten & Khoshgoftaar, 2019
