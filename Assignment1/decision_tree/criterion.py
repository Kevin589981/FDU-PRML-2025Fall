"""
criterion
"""
import math

def get_criterion_function(criterion):
    if criterion == "info_gain":
        return __info_gain
    elif criterion == "info_gain_ratio":
        return __info_gain_ratio
    elif criterion == "gini":
        return __gini_index
    elif criterion == "error_rate":
        return __error_rate


def __label_stat(y, l_y, r_y):
    """Count the number of labels of nodes"""
    left_labels = {}
    right_labels = {}
    all_labels = {}
    for t in y.reshape(-1):
        if t not in all_labels:
            all_labels[t] = 0
        all_labels[t] += 1
    for t in l_y.reshape(-1):
        if t not in left_labels:
            left_labels[t] = 0
        left_labels[t] += 1
    for t in r_y.reshape(-1):
        if t not in right_labels:
            right_labels[t] = 0
        right_labels[t] += 1

    return all_labels, left_labels, right_labels


def __info_gain(y, l_y, r_y):
    """
    Calculate the info gain

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    info_gain = 0.0
    ###########################################################################
    # TODO:                                                                   #
    # Implement this method. Calculate the info gain if splitting y into      #
    # l_y and r_y                                                             #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    def _calculate_entropy(label_counts, total_samples):
        if total_samples == 0:
            return 0
        
        entropy = 0.0
        for label in label_counts:
            p_i = label_counts[label] / total_samples
            entropy -= p_i * math.log2(p_i)
        return entropy
    
    num_parent = y.shape[0]
    num_left = l_y.shape[0]
    num_right = r_y.shape[0]
    entropy_parent = _calculate_entropy(all_labels, num_parent)
    entropy_left = _calculate_entropy(left_labels, num_left)
    entropy_right = _calculate_entropy(right_labels, num_right)
    info_gain = entropy_parent - (num_left / num_parent) * entropy_left - (num_right / num_parent) * entropy_right
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    
    return info_gain


def __info_gain_ratio(y, l_y, r_y):
    """
    Calculate the info gain ratio

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    info_gain = __info_gain(y, l_y, r_y)
    ###########################################################################
    # TODO:                                                                   #
    # Implement this method. Calculate the info gain ratio if splitting y     #
    # into l_y and r_y                                                        #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    num_parent = len(y)
    num_left = len(l_y)
    num_right = len(r_y)
    if num_parent == 0:
        return 0
    p_left = num_left / num_parent
    p_right = num_right / num_parent

    split_info = 0.0
    if p_left > 0:
        split_info -= p_left * math.log2(p_left)
    if p_right > 0:
        split_info -= p_right * math.log2(p_right)
    if split_info == 0:
        return 0
    info_gain_ratio = info_gain / split_info
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    return info_gain_ratio


def __gini_index(y, l_y, r_y):
    """
    Calculate the gini index

    y, l_y, r_y: label array of father node, left child node, right child node
    """
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    before = 0.0
    after = 0.0

    ###########################################################################
    # TODO:                                                                   #
    # Implement this method. Calculate the gini index value before and        #
    # after splitting y into l_y and r_y                                      #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    def _calcualte_Gini(label_counts):
        gini = 1.0
        total_samples = sum(label_counts.values())
        if total_samples == 0:
            return 0
        for count in label_counts.values():
            p_i = count / total_samples
            gini -= p_i ** 2
        return gini
    before = _calcualte_Gini(all_labels)
    num_parent = y.shape[0]
    num_left = l_y.shape[0]
    num_right = r_y.shape[0]
    gini_left = _calcualte_Gini(left_labels)
    gini_right = _calcualte_Gini(right_labels)
    after = (num_left / num_parent) * gini_left + (num_right / num_parent) * gini_right
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    return before - after


def __error_rate(y, l_y, r_y):
    """Calculate the error rate"""
    all_labels, left_labels, right_labels = __label_stat(y, l_y, r_y)
    before = 0.0
    after = 0.0

    ###########################################################################
    # TODO:                                                                   #
    # Implement this method. Calculate the error rate value before and        #
    # after splitting y into l_y and r_y                                      #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    def _calculate_error(label_counts):
        total_samples = sum(label_counts.values())
        if total_samples == 0:
            return 0
        max_count = max(label_counts.values())
        error = 1 - (max_count / total_samples)
        return error
    before = _calculate_error(all_labels)
    num_parent = y.shape[0]
    num_left = l_y.shape[0]
    num_right = r_y.shape[0]
    error_left = _calculate_error(left_labels)
    error_right = _calculate_error(right_labels)
    after = (num_left / num_parent) * error_left + (num_right / num_parent) * error_right
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    return before - after
