# Regression with Neural Networks

A guide to building and training feedforward neural networks for regression tasks with Nanograd.

---

## Table of Contents

- [Overview](#overview)
- [Getting Started](#getting-started)
- [Problem Setup](#problem-setup)
- [Data Preprocessing](#data-preprocessing)
- [Architecture](#architecture)
- [Training](#training)
- [Evaluation](#evaluation)
- [Model Persistence](#model-persistence)
- [Advanced Topics](#advanced-topics)
- [Troubleshooting](#troubleshooting)
- [API Reference](#api-reference)

---

## Overview

This example demonstrates building feedforward neural networks for non-linear function approximation:

- Synthetic non-linear target with multiple features
- Proper data normalization for stable training
- Mini-batch gradient descent with Adam optimizer
- Regression metrics (MSE, MAE, R^2)
- Model save/load functionality
- Interactive prediction mode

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
(load "examples/regression.scm")
(main)  ; Train on synthetic data

;; Or quick test (smaller, faster)
(quick-test)
```

### Expected Output
```
========================================
Neural Network Regression Example
========================================

Generating dataset...
Target function: y = sin(x1) + cos(x2) + x3^2 - 0.5*x4 + noise
Training samples: 5000
Test samples: 1000

Training for 100 epochs...
----------------------------------------
Epoch   1/100 - Loss: 0.523491
Epoch  10/100 - Loss: 0.234567 - Test MSE: 0.245 - MAE: 0.398 - R^2: 0.823
Epoch  20/100 - Loss: 0.145892 - Test MSE: 0.152 - MAE: 0.312 - R^2: 0.897
...
Epoch 100/100 - Loss: 0.048291 - Test MSE: 0.051 - MAE: 0.182 - R^2: 0.956

Test Metrics:
  Mean Squared Error (MSE):  0.0512
  Mean Absolute Error (MAE): 0.1823
  R^2 Score:                  0.9564
```

---

## Problem Setup

### Target Function

We learn a challenging non-linear function:
```
y = sin(x₁) + cos(x₂) + x₃² - 0.5x₄ + noise
```

Where:
- **x₁ ∈ [-3, 3]**: Input to sine function
- **x₂ ∈ [-3, 3]**: Input to cosine function
- **x₃ ∈ [-2, 2]**: Quadratic term
- **x₄ ∈ [-1, 1]**: Linear term
- **noise**: Gaussian, σ = 0.1

### Why This Function?

1. **Non-linear**: Requires neural network (linear regression insufficient)
2. **Multi-variate**: Tests ability to learn feature interactions
3. **Known ground truth**: Can validate predictions
4. **Moderate complexity**: Not too easy, not too hard

### Data Generation
```scheme
(define (target-function x1 x2 x3 x4)
  "True underlying function"
  (+ (sin x1)
     (cos x2)
     (* x3 x3)
     (* -0.5 x4)))

(define (generate-sample)
  "Generate a single (features, target) sample"
  (let ((features (map (lambda (range)
                         (let ((min-val (car range))
                               (max-val (cadr range)))
                           (+ min-val (* (pseudo-random-real) 
                                        (- max-val min-val)))))
                       feature-ranges)))
    
    ;; Compute target with noise
    (let* ((x1 (list-ref features 0))
           (x2 (list-ref features 1))
           (x3 (list-ref features 2))
           (x4 (list-ref features 3))
           (y-true (target-function x1 x2 x3 x4))
           (noise (* 0.1 (- (pseudo-random-real) 0.5)))
           (y (+ y-true noise)))
      
      (cons (list->f32vector features) y))))

(define (generate-dataset n)
  "Generate dataset with n samples"
  (let loop ((i 0) (data '()))
    (if (= i n)
        data
        (loop (+ i 1) (cons (generate-sample) data)))))
```

### Usage
```scheme
;; Generate datasets
(define train-data (shuffle (generate-dataset 5000)))
(define test-data (shuffle (generate-dataset 1000)))
```

---

## Data Preprocessing

### Why Normalize?

**Problem**: Features have different scales
- x₁, x₂ ∈ [-3, 3]
- x₃ ∈ [-2, 2]
- x₄ ∈ [-1, 1]
- y ∈ [-3, 7] (approximately)

**Without normalization**:
- Gradient descent unstable
- Slow convergence
- Poor generalization

**With normalization**:
- Stable training
- Faster convergence
- Better performance

### Normalization Statistics
```scheme
(define-record-type normalization-stats
  (make-normalization-stats feature-means feature-stds target-mean target-std)
  normalization-stats?
  (feature-means get-feature-means)
  (feature-stds get-feature-stds)
  (target-mean get-target-mean)
  (target-std get-target-std))
```

### Computing Statistics
```scheme
(define (compute-normalization-stats dataset)
  "Compute mean and std for features and targets"
  (let ((n (length dataset))
        (feature-sums (make-f32vector num-features 0.0))
        (feature-sq-sums (make-f32vector num-features 0.0))
        (target-sum 0.0)
        (target-sq-sum 0.0))
    
    ;; First pass: compute sums
    (for-each
     (lambda (sample)
       (let ((features (car sample))
             (target (cdr sample)))
         ;; Accumulate feature statistics
         (do ((i 0 (+ i 1)))
             ((= i num-features))
           (let ((val (f32vector-ref features i)))
             (f32vector-set! feature-sums i 
                            (+ (f32vector-ref feature-sums i) val))
             (f32vector-set! feature-sq-sums i
                            (+ (f32vector-ref feature-sq-sums i) (* val val)))))
         ;; Accumulate target statistics
         (set! target-sum (+ target-sum target))
         (set! target-sq-sum (+ target-sq-sum (* target target)))))
     dataset)
    
    ;; Compute means
    (let ((feature-means (make-f32vector num-features))
          (target-mean (/ target-sum n)))
      (do ((i 0 (+ i 1)))
          ((= i num-features))
        (f32vector-set! feature-means i 
                       (/ (f32vector-ref feature-sums i) n)))
      
      ;; Compute standard deviations
      (let ((feature-stds (make-f32vector num-features))
            (target-variance (- (/ target-sq-sum n) (* target-mean target-mean))))
        (do ((i 0 (+ i 1)))
            ((= i num-features))
          (let* ((mean (f32vector-ref feature-means i))
                 (variance (- (/ (f32vector-ref feature-sq-sums i) n)
                             (* mean mean)))
                 (std (sqrt (max 0.0 variance))))
            (f32vector-set! feature-stds i (max std 1e-8))))  ; Avoid divide by zero
        
        (let ((target-std (max (sqrt (max 0.0 target-variance)) 1e-8)))
          (make-normalization-stats feature-means feature-stds 
                                   target-mean target-std))))))
```

**Important**: Compute statistics **only on training data**, then apply to both train and test.

### Applying Normalization
```scheme
(define (normalize-sample sample stats)
  "Normalize a single sample using computed statistics"
  (let ((features (car sample))
        (target (cdr sample))
        (normalized-features (make-f32vector num-features)))
    
    ;; Normalize features: z = (x - μ) / σ
    (do ((i 0 (+ i 1)))
        ((= i num-features))
      (f32vector-set! normalized-features i
                     (/ (- (f32vector-ref features i)
                           (f32vector-ref (get-feature-means stats) i))
                        (f32vector-ref (get-feature-stds stats) i))))
    
    ;; Normalize target
    (let ((normalized-target 
           (/ (- target (get-target-mean stats))
              (get-target-std stats))))
      
      (cons normalized-features normalized-target))))
```

### Denormalization
```scheme
(define (denormalize-prediction pred stats)
  "Convert normalized prediction back to original scale"
  (+ (* pred (get-target-std stats))
     (get-target-mean stats)))
```

**Critical**: Always denormalize predictions before evaluation!

### Complete Workflow
```scheme
;; 1. Compute stats from training data
(define stats (compute-normalization-stats train-data))

;; 2. Normalize both datasets
(define norm-train (map (lambda (s) (normalize-sample s stats)) train-data))
(define norm-test (map (lambda (s) (normalize-sample s stats)) test-data))

;; 3. Train on normalized data
(train model optimizer norm-train stats ...)

;; 4. Denormalize predictions for evaluation
(let ((norm-pred (forward model norm-features)))
  (define pred (denormalize-prediction norm-pred stats)))
```

---

## Architecture

### Network Design

Standard feedforward architecture:
```
Input (4 features)
    ↓
Dense: 4 → 64 + ReLU
    ↓
Dense: 64 → 32 + ReLU
    ↓
Dense: 32 → 16 + ReLU
    ↓
Dense: 16 → 1 (linear output)
    ↓
Output (1 value)
```

### Implementation
```scheme
(define (build-regression-model hidden-sizes)
  "Build feedforward network for regression
   
   Example: (build-regression-model '(64 32 16))
   Creates: Input(4) -> 64 -> 32 -> 16 -> Output(1)"
  
  (let ((layers '()))
    
    ;; Input -> First hidden layer
    (set! layers 
          (cons (make-dense-layer num-features (car hidden-sizes)
                                 activation: (make-relu)
                                 name: "Hidden1")
                layers))
    
    ;; Hidden layers
    (let loop ((sizes hidden-sizes)
               (layer-num 2))
      (when (>= (length sizes) 2)
        (let ((in-size (car sizes))
              (out-size (cadr sizes)))
          (set! layers
                (cons (make-dense-layer in-size out-size
                                       activation: (make-relu)
                                       name: (sprintf "Hidden~A" layer-num))
                      layers))
          (loop (cdr sizes) (+ layer-num 1)))))
    
    ;; Last hidden -> Output (linear activation for regression)
    (set! layers
          (cons (make-dense-layer (last hidden-sizes) 1
                                 activation: (make-identity)
                                 name: "Output")
                layers))
    
    (make-sequential (reverse layers) name: "RegressionModel")))
```

### Layer Details

#### Hidden Layer 1: 4 → 64

**Purpose**: Feature expansion
- Transforms 4 input features into 64-dimensional representation
- **Parameters**: 4×64 + 64 = 320
- **Activation**: ReLU

**Why 64 neurons?**
- Provides rich feature space for non-linear combinations
- Not so large as to overfit on 5K samples
- Standard starting point for small-medium problems

#### Hidden Layer 2: 64 → 32

**Purpose**: Feature refinement
- Bottleneck layer forces abstraction
- **Parameters**: 64×32 + 32 = 2,080
- **Activation**: ReLU

**Why decrease size?**
- Forces network to learn compact representations
- Reduces overfitting (acts as regularization)
- Common in autoencoder-style architectures

#### Hidden Layer 3: 32 → 16

**Purpose**: High-level feature extraction
- Final non-linear transformation before output
- **Parameters**: 32×16 + 16 = 528
- **Activation**: ReLU

#### Output Layer: 16 → 1

**Purpose**: Final prediction
- Single neuron for scalar output
- **Parameters**: 16×1 + 1 = 17
- **Activation**: Identity (linear)

**Why identity activation?**
- Regression outputs can be any real number
- No constraint on output range
- Network learns appropriate scale

### Parameter Count

| Layer | Weights | Biases | Total | Percentage |
|-------|---------|--------|-------|-----------|
| Input→64 | 256 | 64 | 320 | 10.9% |
| 64→32 | 2,048 | 32 | 2,080 | 70.9% |
| 32→16 | 512 | 16 | 528 | 18.0% |
| 16→1 | 16 | 1 | 17 | 0.6% |
| **Total** | **2,832** | **113** | **2,945** | **100%** |

### Alternative Architectures

#### Wider Network (More Capacity)
```scheme
(build-regression-model '(128 64 32))
;; Parameters: ~11,745
;; Use when: More data available, complex function
```

#### Deeper Network (More Abstraction)
```scheme
(build-regression-model '(32 32 32 32))
;; Parameters: ~1,729
;; Use when: Hierarchical features expected
```

#### Shallow Network (Simple, Fast)
```scheme
(build-regression-model '(64 32))
;; Parameters: ~2,433
;; Use when: Simple function, small dataset, fast inference needed
```

### Choosing Architecture

**Rule of thumb**: Parameters ≈ (Training samples) / 10

| Data Size | Recommended Params | Example Architecture |
|-----------|-------------------|---------------------|
| 500 | ~50 | '(16 8) |
| 1,000 | ~100 | '(32 16) |
| 5,000 | ~500 | '(64 32 16) |
| 10,000 | ~1,000 | '(128 64 32) |
| 50,000 | ~5,000 | '(256 128 64 32) |

---

## Training

### Loss Function: Mean Squared Error

For regression, we use MSE loss:
```
MSE = (1/n) ∑ᵢ (yᵢ - ŷᵢ)²
```

Where:
- yᵢ: True value
- ŷᵢ: Predicted value
- n: Number of samples

**Implementation**:
```scheme
(define loss (mse-loss predictions targets reduction: 'mean))
```

**Why MSE?**
- Differentiable everywhere
- Penalizes large errors more (squared term)
- Well-suited for Gaussian noise assumption
- Standard choice for regression

**Alternative**: MAE (Mean Absolute Error)
- More robust to outliers
- Not differentiable at zero
- Generally use MSE unless you have specific outlier concerns

### Training Loop
```scheme
(define (train-epoch model optimizer train-data stats
                     #!key (batch-size 32))
  "Train for one epoch with mini-batch processing"
  (let ((total-loss 0.0)
        (n (length train-data))
        (batches (split-into-batches train-data batch-size)))
    
    (for-each
     (lambda (batch)
       (let* ((actual-batch-size (length batch))
              
              ;; Normalize batch (already normalized, but shown for clarity)
              (normalized-batch batch)
              
              ;; Stack into tensors
              (batch-features (stack-features normalized-batch))
              (batch-targets (stack-targets normalized-batch))
              
              ;; Forward pass
              (predictions (forward model batch-features))
              
              ;; Reshape predictions: (batch, 1) -> (batch,)
              (predictions-flat (squeeze predictions axis: -1))
              
              ;; Compute loss
              (loss (mse-loss predictions-flat batch-targets 
                             reduction: 'mean)))
         
         ;; Accumulate loss
         (set! total-loss (+ total-loss 
                            (* (f32vector-ref (tensor-data loss) 0)
                               actual-batch-size)))
         
         ;; Backward pass
         (backward! loss)
         
         ;; Optimizer step
         (step! optimizer)
         
         ;; Zero gradients
         (zero-grad-layer! model)))
     batches)
    
    ;; Return average loss
    (/ total-loss n)))
```

### Optimizer: Adam
```scheme
(define optimizer 
  (make-adam (parameters model)
             learning-rate: 0.001
             beta1: 0.9
             beta2: 0.999
             epsilon: 1e-8))
```

**Parameters**:
- `learning-rate: 0.001`: Good starting point for most problems
- `beta1: 0.9`: First moment momentum
- `beta2: 0.999`: Second moment momentum
- `epsilon: 1e-8`: Numerical stability

### Learning Rate Scheduling

**Step decay** (recommended):
```scheme
(when (= (modulo epoch 30) 0)
  (let ((new-lr (* (get-learning-rate optimizer) 0.5)))
    (set-learning-rate! optimizer new-lr)
    (printf "Learning rate: ~A\n" new-lr)))
```

Reduces LR by 50% every 30 epochs.

### Batch Processing

#### Stacking Features
```scheme
(define (stack-features batch)
  "Stack batch features into 2D tensor (batch_size, num_features)"
  (let* ((batch-size (length batch))
         (batched-data (make-f32vector (* batch-size num-features) 0.0)))
    
    (do ((i 0 (+ i 1)))
        ((= i batch-size))
      (let ((features (car (list-ref batch i)))
            (offset (* i num-features)))
        (do ((j 0 (+ j 1)))
            ((= j num-features))
          (f32vector-set! batched-data (+ offset j)
                         (f32vector-ref features j)))))
    
    (make-tensor32 batched-data (list batch-size num-features)
                   requires-grad?: #f)))
```

#### Stacking Targets
```scheme
(define (stack-targets batch)
  "Stack batch targets into 1D tensor (batch_size,)"
  (let* ((batch-size (length batch))
         (target-data (make-f32vector batch-size 0.0)))
    
    (do ((i 0 (+ i 1)))
        ((= i batch-size))
      (f32vector-set! target-data i (cdr (list-ref batch i))))
    
    (make-tensor32 target-data (list batch-size))))
```

### Complete Training Example
```scheme
(define (main)
  ;; Generate and normalize data
  (define train-data (shuffle (generate-dataset 5000)))
  (define test-data (shuffle (generate-dataset 1000)))
  (define stats (compute-normalization-stats train-data))
  
  ;; Build model
  (define model (build-regression-model '(64 32 16)))
  (define optimizer (make-adam (parameters model) 
                               learning-rate: 0.001))
  
  ;; Training loop
  (do ((epoch 1 (+ epoch 1)))
      ((> epoch 100))
    
    ;; Train
    (let ((train-loss (train-epoch model optimizer train-data stats
                                   batch-size: 32)))
      (printf "Epoch ~3d/100 - Loss: ~A" epoch train-loss)
      
      ;; Evaluate every 10 epochs
      (when (= (modulo epoch 10) 0)
        (let-values (((mse mae r2 _ __)
                      (evaluate model test-data stats)))
          (printf " - MSE: ~A - MAE: ~A - R^2: ~A" mse mae r2)))
      
      (printf "\n"))
    
    ;; Learning rate decay
    (when (= (modulo epoch 30) 0)
      (set-learning-rate! optimizer 
        (* (get-learning-rate optimizer) 0.5)))))
```

---

## Evaluation

### Metrics

#### Mean Squared Error (MSE)
```scheme
(define (mean-squared-error predictions targets)
  "Compute MSE between predictions and targets"
  (let ((n (f32vector-length predictions))
        (sum-sq-error 0.0))
    (do ((i 0 (+ i 1)))
        ((= i n) (/ sum-sq-error n))
      (let ((diff (- (f32vector-ref predictions i)
                     (f32vector-ref targets i))))
        (set! sum-sq-error (+ sum-sq-error (* diff diff)))))))
```

**Interpretation**:
- Lower is better
- Same units as target² (squared)
- Sensitive to outliers

#### Mean Absolute Error (MAE)
```scheme
(define (mean-absolute-error predictions targets)
  "Compute MAE between predictions and targets"
  (let ((n (f32vector-length predictions))
        (sum-abs-error 0.0))
    (do ((i 0 (+ i 1)))
        ((= i n) (/ sum-abs-error n))
      (let ((diff (abs (- (f32vector-ref predictions i)
                          (f32vector-ref targets i)))))
        (set! sum-abs-error (+ sum-abs-error diff))))))
```

**Interpretation**:
- Lower is better
- Same units as target
- More robust to outliers than MSE

#### R^2 Score (Coefficient of Determination)
```scheme
(define (r-squared predictions targets)
  "Compute R^2 score
   R^2 = 1 - (SS_res / SS_tot)
   where SS_res = sum of squared residuals
         SS_tot = total sum of squares"
  (let ((n (f32vector-length predictions))
        (target-mean 0.0))
    
    ;; Compute target mean
    (do ((i 0 (+ i 1)))
        ((= i n))
      (set! target-mean (+ target-mean (f32vector-ref targets i))))
    (set! target-mean (/ target-mean n))
    
    ;; Compute SS_res and SS_tot
    (let ((ss-res 0.0)
          (ss-tot 0.0))
      (do ((i 0 (+ i 1)))
          ((= i n))
        (let ((pred (f32vector-ref predictions i))
              (target (f32vector-ref targets i)))
          (set! ss-res (+ ss-res (* (- target pred) (- target pred))))
          (set! ss-tot (+ ss-tot (* (- target target-mean) 
                                   (- target target-mean))))))
      
      (if (< ss-tot 1e-10)
          0.0  ; Perfect predictions if no variance
          (- 1.0 (/ ss-res ss-tot))))))
```

**Interpretation**:
- Range: (-∞, 1]
- **1.0**: Perfect predictions
- **0.0**: Model as good as mean baseline
- **<0**: Model worse than baseline
- Best metric for overall model quality

### Evaluation Function
```scheme
(define (evaluate model test-data stats #!key (batch-size 64))
  "Evaluate model on test data, returning denormalized metrics"
  (let ((all-predictions '())
        (all-targets '())
        (batches (split-into-batches test-data batch-size)))
    
    (for-each
     (lambda (batch)
       (let* (;; Normalize batch
              (normalized-batch (map (lambda (s) (normalize-sample s stats))
                                    batch))
              
              ;; Stack into tensors (no gradients)
              (batch-features (stack-features normalized-batch))
              (batch-features-no-grad 
               (make-tensor32 (tensor-data batch-features)
                             (tensor-shape batch-features)
                             requires-grad?: #f))
              
              ;; Forward pass
              (predictions (forward model batch-features-no-grad))
              (predictions-flat (squeeze predictions axis: -1))
              (pred-data (tensor-data predictions-flat)))
         
         ;; Denormalize and collect
         (do ((i 0 (+ i 1)))
             ((= i (length batch)))
           (let* ((norm-pred (f32vector-ref pred-data i))
                  (norm-target (cdr (list-ref normalized-batch i)))
                  (pred (denormalize-prediction norm-pred stats))
                  (target (denormalize-prediction norm-target stats)))
             (set! all-predictions (cons pred all-predictions))
             (set! all-targets (cons target all-targets))))))
     batches)
    
    ;; Convert to vectors
    (let ((pred-vec (list->f32vector (reverse all-predictions)))
          (target-vec (list->f32vector (reverse all-targets))))
      
      (values (mean-squared-error pred-vec target-vec)
              (mean-absolute-error pred-vec target-vec)
              (r-squared pred-vec target-vec)
              pred-vec
              target-vec))))
```

### Visualization

#### Sample Predictions
```scheme
(define (print-prediction-samples predictions targets n-samples)
  "Print sample predictions vs actual values"
  (printf "\nSample Predictions:\n")
  (printf "%-10s %-15s %-15s %-15s\n" "Sample" "Predicted" "Actual" "Error")
  (printf "%-10s %-15s %-15s %-15s\n" "------" "---------" "------" "-----")
  
  (let ((n (min n-samples (f32vector-length predictions))))
    (do ((i 0 (+ i 1)))
        ((= i n))
      (let* ((pred (f32vector-ref predictions i))
             (actual (f32vector-ref targets i))
             (error (- pred actual)))
        (printf "%-10d %-15.4f %-15.4f %-15.4f\n" 
                (+ i 1) pred actual error)))))
```

#### Error Analysis
```scheme
(define (analyze-errors predictions targets)
  "Analyze prediction error distribution"
  (let ((n (f32vector-length predictions))
        (errors (make-f32vector (f32vector-length predictions))))
    
    ;; Compute errors
    (do ((i 0 (+ i 1)))
        ((= i n))
      (f32vector-set! errors i 
                     (- (f32vector-ref predictions i)
                        (f32vector-ref targets i))))
    
    ;; Compute statistics
    (let ((min-error +inf.0)
          (max-error -inf.0)
          (sum-error 0.0)
          (sum-abs-error 0.0))
      
      (do ((i 0 (+ i 1)))
          ((= i n))
        (let ((err (f32vector-ref errors i)))
          (set! min-error (min min-error err))
          (set! max-error (max max-error err))
          (set! sum-error (+ sum-error err))
          (set! sum-abs-error (+ sum-abs-error (abs err)))))
      
      (let ((mean-error (/ sum-error n))
            (mae (/ sum-abs-error n)))
        
        ;; Compute std dev
        (let ((sum-sq-diff 0.0))
          (do ((i 0 (+ i 1)))
              ((= i n))
            (let ((diff (- (f32vector-ref errors i) mean-error)))
              (set! sum-sq-diff (+ sum-sq-diff (* diff diff)))))
          
          (let ((std-error (sqrt (/ sum-sq-diff n))))
            
            (printf "\nError Analysis:\n")
            (printf "  Mean Error:        %10.4f\n" mean-error)
            (printf "  Std Dev of Error:  %10.4f\n" std-error)
            (printf "  Min Error:         %10.4f\n" min-error)
            (printf "  Max Error:         %10.4f\n" max-error)
            (printf "  Mean Absolute Err: %10.4f\n" mae)))))))
```

---

## Model Persistence

### Saving
```scheme
(define (save-regression-model model filepath)
  "Save regression model to file"
  (printf "Saving model to ~A...\n" filepath)
  (save-model model filepath)
  (printf "Model saved successfully!\n"))
```

### Loading
```scheme
(define (load-regression-model filepath)
  "Load regression model from file"
  (printf "Loading model from ~A...\n" filepath)
  (let ((model (load-model filepath)))
    (printf "Model loaded successfully!\n")
    model))
```

### Checkpointing
```scheme
(define (save-checkpoint model optimizer epoch train-loss stats filepath)
  "Save training checkpoint with normalization stats"
  (printf "\nSaving checkpoint at epoch ~A...\n" epoch)
  (save-regression-model model filepath)
  
  ;; Save metadata and normalization stats
  (let ((metadata-file (string-append filepath ".meta")))
    (with-output-to-file metadata-file
      (lambda ()
        (printf "epoch: ~A\n" epoch)
        (printf "train-loss: ~A\n" train-loss)
        (printf "timestamp: ~A\n" (current-seconds))
        ;; Save normalization stats
        (printf "feature-means: ~A\n" 
                (f32vector->list (get-feature-means stats)))
        (printf "feature-stds: ~A\n"
                (f32vector->list (get-feature-stds stats)))
        (printf "target-mean: ~A\n" (get-target-mean stats))
        (printf "target-std: ~A\n" (get-target-std stats)))))
  
  (printf "Checkpoint saved!\n"))
```

**Critical**: Save normalization statistics with model for correct predictions!

---

## Advanced Topics

### Interactive Prediction
```scheme
(define (predict-interactive model stats)
  "Interactive prediction loop"
  (printf "\nInteractive Prediction Mode\n")
  (printf "Enter feature values (or 'quit' to exit)\n\n")
  
  (let loop ()
    (printf "\nEnter x1 (range -3 to 3): ")
    (flush-output)
    (let ((input (read-line)))
      (if (or (eof-object? input) (string=? input "quit"))
          (printf "\nExiting.\n")
          (let ((x1 (string->number input)))
            ;; Read remaining features...
            (let ((x2 ...) (x3 ...) (x4 ...))
              ;; Make prediction
              (let* ((features (list->f32vector (list x1 x2 x3 x4)))
                     (sample (cons features 0.0))
                     (normalized (normalize-sample sample stats))
                     (input-tensor 
                      (make-tensor32 (car normalized)
                                   (list num-features)
                                   requires-grad?: #f))
                     (pred-tensor (forward model input-tensor))
                     (pred-normalized 
                      (f32vector-ref (tensor-data pred-tensor) 0))
                     (prediction 
                      (denormalize-prediction pred-normalized stats))
                     (true-value (target-function x1 x2 x3 x4)))
                
                (printf "\nPrediction: %.4f\n" prediction)
                (printf "True value: %.4f\n" true-value)
                (printf "Error:      %.4f\n" 
                        (abs (- prediction true-value))))
              
              (loop))))))))
```

### Handling Different Input Sizes
```scheme
;; Flexible architecture builder
(define (build-flexible-model input-size hidden-sizes output-size)
  "Build model for any input/output size"
  (let ((layers '()))
    
    ;; Input layer
    (set! layers 
          (cons (make-dense-layer input-size (car hidden-sizes)
                                 activation: (make-relu))
                layers))
    
    ;; Hidden layers
    (let loop ((sizes hidden-sizes) (layer-num 2))
      (when (>= (length sizes) 2)
        (set! layers
              (cons (make-dense-layer (car sizes) (cadr sizes)
                                     activation: (make-relu))
                    layers))
        (loop (cdr sizes) (+ layer-num 1))))
    
    ;; Output layer
    (set! layers
          (cons (make-dense-layer (last hidden-sizes) output-size
                                 activation: (make-identity))
                layers))
    
    (make-sequential (reverse layers))))
```

### Multi-Output Regression
```scheme
;; For predicting multiple targets
(define (build-multi-output-model input-size hidden-sizes output-size)
  "Build model that outputs multiple values"
  (build-flexible-model input-size hidden-sizes output-size))

;; Example: Predict (y1, y2, y3)
(define model (build-multi-output-model 4 '(64 32 16) 3))

;; Loss: MSE on each output
(define (multi-output-loss predictions targets)
  (mse-loss predictions targets reduction: 'mean))
```

---

## Troubleshooting

### Loss Not Decreasing

**Symptoms**:
- Loss stays constant or oscillates
- No improvement over many epochs

**Solutions**:

1. **Check learning rate**
```scheme
   ;; Try lower
   (set-learning-rate! optimizer 0.0001)  ; was 0.001
   
   ;; Or higher
   (set-learning-rate! optimizer 0.01)
```

2. **Check normalization**
```scheme
   ;; Verify stats computed correctly
   (printf "Feature means: ~A\n" (get-feature-means stats))
   (printf "Feature stds:  ~A\n" (get-feature-stds stats))
```

3. **Check data quality**
```scheme
   ;; Plot some samples
   (for-each
     (lambda (sample)
       (printf "Features: ~A -> Target: ~A\n"
               (car sample) (cdr sample)))
     (take train-data 10))
```

### High Training Error

**Symptoms**:
- Training MSE remains high
- Poor R^2 score (<0.5)

**Solutions**:

1. **Increase model capacity**
```scheme
   (build-regression-model '(128 64 32))  ; was '(64 32 16)
```

2. **Train longer**
```scheme
   (do ((epoch 1 (+ epoch 1)))
       ((> epoch 200))  ; was 100
     ...)
```

3. **Try different architecture**
```scheme
   ;; Deeper
   (build-regression-model '(32 32 32 32))
```

### Overfitting

**Symptoms**:
- Training MSE low, test MSE high
- Large gap between train and test R^2

**Solutions**:

1. **Reduce model capacity**
```scheme
   (build-regression-model '(32 16))  ; was '(64 32 16)
```

2. **More training data**
```scheme
   (generate-dataset 10000)  ; was 5000
```

3. **Early stopping**
```scheme
   (when (> test-mse prev-best-mse)
     (set! no-improve-count (+ no-improve-count 1))
     (when (> no-improve-count patience)
       (stop-training!)))
```

### Predictions Out of Range

**Symptoms**:
- Predictions unreasonably large/small
- NaN or inf values

**Solutions**:

1. **Check denormalization**
```scheme
   ;; Make sure using correct stats
   (denormalize-prediction pred stats)  ; not different stats!
```

2. **Clip predictions**
```scheme
   (define (clip pred min-val max-val)
     (max min-val (min max-val pred)))
```

3. **Check for numerical instability**
```scheme
   ;; Look for NaN in gradients
   (for-each
     (lambda (param)
       (when (any-nan? (tensor-grad param))
         (error "NaN gradient detected!")))
     (parameters model))
```

---

## API Reference

### Model Construction
```scheme
(build-regression-model hidden-sizes) → model
;; Example: (build-regression-model '(64 32 16))

(build-flexible-model input-size hidden-sizes output-size) → model
;; For custom input/output sizes
```

### Training
```scheme
(train-epoch model optimizer train-data stats 
             #!key batch-size) → loss

(make-adam parameters #!key learning-rate beta1 beta2 epsilon) → optimizer

(step! optimizer) → void
(set-learning-rate! optimizer new-lr) → void
(get-learning-rate optimizer) → float
(zero-grad-layer! model) → void
```

### Evaluation
```scheme
(evaluate model test-data stats 
          #!key batch-size) → (values mse mae r2 predictions targets)

(mean-squared-error predictions targets) → float
(mean-absolute-error predictions targets) → float
(r-squared predictions targets) → float
```

### Data Preprocessing
```scheme
(generate-dataset n) → dataset
(compute-normalization-stats dataset) → stats
(normalize-sample sample stats) → normalized-sample
(denormalize-prediction pred stats) → denormalized-pred
```

### Model Persistence
```scheme
(save-regression-model model filepath) → void
(load-regression-model filepath) → model
(save-checkpoint model optimizer epoch train-loss stats filepath) → void
```

---

## Complete Example
```scheme
(load "regression.scm")

;; 1. Generate data
(set-random-seed! 42)
(define train-data (shuffle (generate-dataset 5000)))
(define test-data (shuffle (generate-dataset 1000)))

;; 2. Compute normalization
(define stats (compute-normalization-stats train-data))

;; 3. Build model
(define model (build-regression-model '(64 32 16)))

;; 4. Create optimizer
(define optimizer (make-adam (parameters model) 
                             learning-rate: 0.001))

;; 5. Train
(do ((epoch 1 (+ epoch 1)))
    ((> epoch 100))
  (let ((loss (train-epoch model optimizer train-data stats
                           batch-size: 32)))
    (printf "Epoch ~A - Loss: ~A\n" epoch loss)
    
    (when (= (modulo epoch 10) 0)
      (let-values (((mse mae r2 _ __)
                    (evaluate model test-data stats)))
        (printf "  Test - MSE: ~A MAE: ~A R^2: ~A\n" mse mae r2)))))

;; 6. Save model
(save-checkpoint model optimizer 100 
                 (train-epoch model optimizer train-data stats)
                 stats "final-model.ngrd")

;; 7. Make predictions
(define test-sample (car test-data))
(define features (car test-sample))
(define input (make-tensor32 (car (normalize-sample test-sample stats))
                            (list num-features)
                            requires-grad?: #f))
(define pred (denormalize-prediction 
              (f32vector-ref (tensor-data (forward model input)) 0)
              stats))
(printf "Prediction: ~A, Actual: ~A\n" pred (cdr test-sample))
```
