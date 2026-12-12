def board_metrics(pairs):
    # pairs: iterable of (ground_truth, prediction), each mapping algebraic square to class.
    squares = [f + r for r in '12345678' for f in 'abcdefgh']
    errors = []
    for gt, pred in pairs:
        if pred is None:
            errors.append(64)  # rejected board: count all squares wrong
            continue
        errors.append(sum(gt.get(s, 'empty') != pred.get(s, 'empty') for s in squares))
    if not errors:
        raise ValueError('No boards supplied')
    n = len(errors)
    return dict(per_square_accuracy=1-sum(errors)/(64*n),
                mean_wrong_squares=sum(errors)/n,
                at_most_one_error=sum(e<=1 for e in errors)/n,
                exact_board_accuracy=sum(e==0 for e in errors)/n)
