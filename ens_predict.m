function p = ens_predict(Xtr, ytr, Xte, hid, nEns)
    p = zeros(size(Xte, 1), 1);
    for s = 1:nEns
        net = train_net(Xtr, ytr, hid, 100 + s);
        o = net(Xte');
        p = p + o(2,:)' / nEns;
    end
end