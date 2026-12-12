function net = train_net(Xtr, ytr, hid, seed)
    rng(seed);
    T = [1 - ytr'; ytr'];                           % 2 x n: рядок 2 = «дисбаланс»
    net = patternnet(hid);
    net.trainFcn = 'trainscg';
    net.divideFcn = 'dividerand';                   % лише для ранньої зупинки
    net.divideParam.trainRatio = 0.85;
    net.divideParam.valRatio   = 0.15;
    net.divideParam.testRatio  = 0;
    net.performParam.regularization = 0.1;
    net.trainParam.showWindow = false;
    net.trainParam.epochs = 300;
    net = train(net, Xtr', T);
end