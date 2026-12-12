function F = make_feat(L, setname, Lr)
% L = [L1 L2 L3 Ln] у дБ; Lr - еталон сеансу (лише для delta)
    switch setname
        case 'abs'
            F = L;
        case 'rel'
            F = [L(:,1) - L(:,3), L(:,1) - L(:,2), L(:,1) - L(:,4)];
        case 'delta'
            F = L - Lr;
        otherwise
            error('Невідомий набір ознак: %s', setname);
    end
end