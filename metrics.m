function M = metrics(y, yh)
    TP = sum(y == 1 & yh == 1);  TN = sum(y == 0 & yh == 0);
    FP = sum(y == 0 & yh == 1);  FN = sum(y == 1 & yh == 0);
    M.acc = (TP + TN) / numel(y);
    M.P   = TP / max(TP + FP, 1);
    M.R   = TP / max(TP + FN, 1);
    M.F1  = 2*M.P*M.R / max(M.P + M.R, eps);
    M.C   = [TN FP; FN TP];
end