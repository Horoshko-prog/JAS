function [X, y, wr, ws] = build_set(Wc, sess, cls, setname)
    usess = unique(sess);
    Lr = zeros(numel(usess), 4);
    refi = zeros(numel(usess), 1);
    if strcmp(setname, 'delta')
        for k = 1:numel(usess)
            i0 = find(sess == usess(k) & cls == 0, 1, 'first');
            if isempty(i0)
                error('Сеанс %d не має запису норми (еталона).', usess(k));
            end
            refi(k) = i0;
            Lr(k,:) = median(20*log10(Wc{i0}(:,1:4) + 1e-9), 1);
        end
    end
    X = []; y = []; wr = []; ws = [];
    for i = 1:numel(Wc)
        L = 20*log10(Wc{i}(:,1:4) + 1e-9);
        k = find(usess == sess(i));
        if strcmp(setname, 'delta') && i == refi(k)
            continue;                              % еталон сеансу в набір не входить
        end
        F = make_feat(L, setname, Lr(k,:));
        n = size(F, 1);
        X  = [X;  F];                              %#ok<AGROW>
        y  = [y;  repmat(cls(i),  n, 1)];          %#ok<AGROW>
        wr = [wr; repmat(i,       n, 1)];          %#ok<AGROW>
        ws = [ws; repmat(sess(i), n, 1)];          %#ok<AGROW>
    end
end