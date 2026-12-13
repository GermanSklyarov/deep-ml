def safe_div(a, b):
    return a / b if b != 0 else 0.0
  
def performance_metrics(actual: list[int], predicted: list[int]) -> tuple:
    # Implement your code here
    confusion_matrix = [[0, 0], [0, 0]]
    for y_true, y_pred in zip(actual, predicted):
        confusion_matrix[1 - y_true][1 - y_pred] += 1
    
    (tp, fn), (fp, tn) = confusion_matrix
    accuracy = safe_div(tp + tn, len(actual))
    specificity = safe_div(tn, tn + fp)
    negativePredictive = safe_div(tn, tn + fn)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    
    return confusion_matrix, round(accuracy, 3), round(f1, 3), round(specificity, 3), round(negativePredictive, 3)
