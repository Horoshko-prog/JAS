function [pNN, pBL] = run_cv(X, y, wr, ws, cvmode, hid, nEns)
% Leave-one-group-out: група = сеанс або запис. Вікна одного запису
% ніколи не бувають одночасно в навчанні й тесті.
    if strcmp(cvmode, 'session') && numel(unique(ws)) > 1
        g = ws;
    else
        g = wr;
        if strcmp(cvmode, 'session')
            fprintf('(сеанс лише один - валідація по записах)\n');
        end
    end
    ug  = unique(g);
    pNN = nan(size(y));
    pBL = nan(size(y));
    x1  = X(:,1);
    for k = 1:numel(ug)
        te = (g == ug(k));
        tr = ~te;
        if numel(unique(y(tr))) < 2, continue; end
        mu  = mean(X(tr,:), 1);
        sd  = std(X(tr,:), 0, 1) + 1e-9;
        Xtr = (X(tr,:) - mu) ./ sd;
        Xte = (X(te,:) - mu) ./ sd;
        pNN(te) = ens_predict(Xtr, y(tr), Xte, hid, nEns);
        % базова модель: поріг за першою ознакою набору
        m0 = median(x1(tr & y == 0));
        m1 = median(x1(tr & y == 1));
        sg = sign(m1 - m0);
        if sg == 0, sg = 1; end
        pBL(te) = double(sg * (x1(te) - (m0 + m1)/2) > 0);
    end
end