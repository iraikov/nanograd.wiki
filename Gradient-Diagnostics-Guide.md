# Gradient Diagnostics Guide

A guide to detecting and handling exploding and vanishing gradients in neural network training.

## Overview

Gradient health monitoring is essential for stable neural network
training. This guide covers detection strategies, diagnostic tools,
and remediation techniques for the nanograd framework.

## Table of Contents

1. [Understanding Gradient Problems](#understanding-gradient-problems)
2. [Detection Strategies](#detection-strategies)
3. [Monitoring Architecture](#monitoring-architecture)
4. [Remediation Techniques](#remediation-techniques)
5. [Best Practices](#best-practices)
6. [Integration Examples](#integration-examples)

---

## Understanding Gradient Problems

### Exploding Gradients

**Symptoms:**
- Gradient norms suddenly spike to very large values (>10)
- Loss becomes NaN or Inf
- Parameter updates are massive
- Training becomes unstable or diverges

**Common Causes:**
- Learning rate too high
- Deep networks without normalization
- Poor weight initialization
- Accumulating multiplications through many layers

### Vanishing Gradients

**Symptoms:**
- Gradient norms approach zero (<1e-7)
- Training stops making progress
- Early layers don't update
- Loss plateaus at suboptimal value

**Common Causes:**
- Saturating activation functions (sigmoid, tanh)
- Deep networks without skip connections
- Poor weight initialization
- Learning rate too small

---

## Detection Strategies

### 1. Gradient Norm Monitoring

**L2 Norm (Euclidean):**
```scheme
(define norm (compute-gradient-norm parameters norm-type: 'l2))
```

- Global measure across all parameters
- Healthy range: 0.01 - 5.0 (depends on architecture)
- Exploding: > 10.0
- Vanishing: < 1e-7

**Infinity Norm (Max Absolute Value):**
```scheme
(define norm (compute-gradient-norm parameters norm-type: 'inf))
```

- Most sensitive to outliers
- Detects individual problematic gradients
- **Healthy range**: 0.001 - 2.0
- **Exploding**: > 5.0
- **Vanishing**: < 1e-8

### 2. Layer-wise Analysis

Monitor gradients separately for each layer:

```scheme
(let ((stats (gradient-stats parameters)))
  (for-each
   (lambda (layer-stat)
     (printf "Layer ~A: norm=~A\n" 
             (cdr (assoc 'layer layer-stat))
             (cdr (assoc 'l2-norm layer-stat))))
   (cdr (assoc 'layer-stats stats))))
```

Key metrics:
- Gradient ratio: Max layer norm / Min layer norm
- Healthy: < 10:1
- Warning: 10:1 - 100:1
- Critical: > 100:1

### 3. Temporal Patterns

Track gradient norms over time:

```scheme
(define monitor (make-gradient-monitor))

;; In training loop
(record-step! monitor step-num parameters)

;; Analyze trends
(diagnose-training monitor)
```

Warning signs:
- Exponential growth (exploding)
- Exponential decay (vanishing)
- High variance (instability)
- Sudden spikes (numerical issues)

### 4. Health Checks

Automatic detection:

```scheme
(define health (check-gradient-health parameters
                                     exploding-threshold: 10.0
                                     vanishing-threshold: 1e-7
                                     warn?: #t))
```

Returns:
- `healthy?`: Boolean overall status
- `issues`: List of detected problems
- `stats`: Detailed statistics

---

## Monitoring Architecture

### Gradient Monitor Object

The `gradient-monitor` object tracks training history:

```scheme
(define monitor (make-gradient-monitor 
                 exploding-threshold: 10.0
                 vanishing-threshold: 1e-7
                 history-size: 100))
```

Usage pattern:
```scheme
;; In training loop
(backward! loss)
(record-step! monitor step params)

;; Periodic diagnosis
(when (zero? (modulo step 100))
  (let ((diagnosis (diagnose-training monitor)))
    (printf "Health: ~A\n" diagnosis)))
```

### Statistics Collection

```scheme
(define stats (gradient-stats parameters))
```

Returns the following statistics:
- Global metrics: L2 norm, infinity norm
- Layer-wise metrics: Per-parameter statistics
- Distribution info: Mean, max, min gradients

---

## Remediation Techniques

### 1. Gradient Clipping

Most effective for exploding gradients:

```scheme
;; Clip by global norm
(clip-gradients! parameters max-norm: 1.0)

;; Returns #t if clipping was applied
```

When to use:
- Always as a safety net
- RNNs and deep networks
- During fine-tuning
- With high learning rates

Recommended thresholds:
- Conservative: 1.0
- Moderate: 5.0
- Aggressive: 10.0

### 2. Learning Rate Adjustment

Adaptive learning rate:

```scheme
(let ((grad-norm (compute-gradient-norm params)))
  (cond
   ((> grad-norm 10.0)
    (set-learning-rate! opt (* (get-learning-rate opt) 0.5)))
   ((< grad-norm 1e-6)
    (set-learning-rate! opt (* (get-learning-rate opt) 2.0)))))
```

Strategies:
- Reduce for exploding gradients (÷2 or ÷10)
- Increase for vanishing gradients (×2 or ×10)
- Warmup: Start small, gradually increase
- Decay: Reduce over time

### 3. Architecture Changes

For vanishing gradients:
- Use ReLU instead of sigmoid/tanh
- Add skip connections (ResNet-style)
- Use batch normalization
- Reduce network depth
- Better weight initialization (He, Xavier)

For exploding gradients:
- Add layer normalization
- Use smaller initialization scale
- Reduce network width
- Add dropout for regularization

---

## Best Practices

### 1. Always Monitor

```scheme
(define monitor (make-gradient-monitor))

;; Every training step
(backward! loss)
(record-step! monitor step params)
(clip-gradients! params max-norm: 5.0)  ; Safety net
(step! optimizer)
```

### 2. Set Appropriate Thresholds

Architecture-dependent thresholds:

| Network Type | Exploding | Vanishing |
|--------------|-----------|-----------|
| Shallow (1-3 layers) | 10.0 | 1e-7 |
| Medium (4-10 layers) | 5.0 | 1e-6 |
| Deep (>10 layers) | 2.0 | 1e-5 |
| RNN/LSTM | 1.0 | 1e-6 |

### 3. Periodic Reporting

```scheme
(when (zero? (modulo epoch 10))
  (let ((diagnosis (diagnose-training monitor)))
    (printf "Epoch ~A:\n" epoch)
    (printf "  Mean gradient: ~A\n" 
            (cdr (assoc 'mean-gradient-norm diagnosis)))
    (printf "  Warnings: ~A\n" 
            (cdr (assoc 'warning-count diagnosis)))))
```

### 4. Early Stopping

```scheme
(when (has-exploding-gradients? params threshold: 100.0)
  (printf "FATAL: Unrecoverable gradient explosion!\n")
  (printf "Stopping training and reverting to last checkpoint.\n")
  (exit 1))
```

### 5. Layer-wise Analysis for Deep Networks

```scheme
(when (> (length parameters) 10)  ; Deep network
  (let ((stats (gradient-stats parameters)))
    ;; Check for gradient imbalance
    (detect-gradient-imbalance stats)))
```

---

## Integration Examples

### Basic Integration

```scheme
(define (train-with-monitoring model data optimizer)
  (let ((monitor (make-gradient-monitor))
        (params (parameters model)))
    
    (do ((epoch 0 (+ epoch 1)))
        ((= epoch 100))
      
      ;; Training
      (for-each
       (lambda (sample)
         (let* ((x (car sample))
                (y (cdr sample))
                (output (forward model x))
                (loss (mse-loss output y)))
           
           (backward! loss)
           (record-step! monitor epoch params)
           (clip-gradients! params max-norm: 5.0)
           (step! optimizer)
           (zero-grad-layer! model)))
       data)
      
      ;; Periodic check
      (when (zero? (modulo epoch 10))
        (print-gradient-report params (format #f "Epoch ~A" epoch))))))
```

### Advanced: Adaptive Training

```scheme
(define (adaptive-train model data)
  (let* ((params (parameters model))
         (opt (make-adam params learning-rate: 0.01))
         (monitor (make-gradient-monitor))
         (patience 5)
         (bad-steps 0))
    
    (do ((epoch 0 (+ epoch 1)))
        ((or (= epoch 1000) (> bad-steps patience)))
      
      (train-epoch model data opt monitor)
      
      ;; Check health
      (let ((diagnosis (diagnose-training monitor)))
        (let ((unhealthy (cdr (assoc 'unhealthy-steps diagnosis))))
          
          (cond
           ;; Too many unhealthy steps
           ((> unhealthy 5)
            (set! bad-steps (+ bad-steps 1))
            (printf "Unhealthy training (patience: ~A/~A)\n" 
                    bad-steps patience)
            
            ;; Try reducing learning rate
            (set-learning-rate! opt (* (get-learning-rate opt) 0.5)))
           
           ;; Healthy step
           (else
            (set! bad-steps 0))))))))
```

### With Checkpointing

```scheme
(define (train-with-checkpoints model data)
  (let ((monitor (make-gradient-monitor))
        (best-loss infinity)
        (best-params #f))
    
    (do ((epoch 0 (+ epoch 1)))
        ((= epoch 100))
      
      (let ((epoch-loss (train-epoch model data opt monitor)))
        
        ;; Save if best
        (when (< epoch-loss best-loss)
          (set! best-loss epoch-loss)
          (set! best-params (save-parameters model)))
        
        ;; Check for explosion
        (when (has-exploding-gradients? (parameters model) threshold: 50.0)
          (printf "Gradient explosion! Reverting to checkpoint.\n")
          (restore-parameters model best-params)
          (set-learning-rate! opt (* (get-learning-rate opt) 0.1)))))))
```

---

## Diagnostic Checklist

When training exhibits problems:

- Check gradient norms (L2 and infinity)
- Analyze layer-wise gradient distribution
- Review learning rate appropriateness
- Verify activation function choices
- Examine weight initialization
- Check for numerical overflow (NaN, Inf)
- Review batch size and data normalization
- Consider architecture modifications
- Enable gradient clipping
- Try different optimizer

---

## Quick Reference

### Detection Functions

```scheme
;; Basic checks
(has-exploding-gradients? params threshold: 10.0)
(has-vanishing-gradients? params threshold: 1e-7)

;; Comprehensive
(check-gradient-health params)

;; Statistics
(gradient-stats params)
(compute-gradient-norm params norm-type: 'l2)
```

### Remediation Functions

```scheme
;; Clipping
(clip-gradients! params max-norm: 5.0)

;; Learning rate
(suggest-learning-rate params current-lr grad-norm)
(set-learning-rate! optimizer new-lr)

;; Reporting
(print-gradient-report params "Label")
```

### Monitoring

```scheme
;; Create monitor
(make-gradient-monitor exploding-threshold: 10.0
                       vanishing-threshold: 1e-7)

;; Record and diagnose
(record-step! monitor step params)
(diagnose-training monitor)
(get-gradient-history monitor)
```

---

## Further Reading

- **Batch Normalization**: Ioffe & Szegedy (2015)
- **Layer Normalization**: Ba et al. (2016)
- **Gradient Clipping**: Pascanu et al. (2013)
- **Residual Networks**: He et al. (2015)
- **Adam Optimizer**: Kingma & Ba (2014)
