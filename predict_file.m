function [p, pm] = predict_file(filename, model, ref_file)
% p - P(дисбаланс) по вікнах, pm - середнє по запису (рішення: pm > 0.5)
    W = win_features(filename, model.f_rot, model.t_from, model.t_to, model.win, model.step);
    L = 20*log10(W(:,1:4) + 1e-9);
    Lr = [];
    if strcmp(model.set, 'delta')
        Wr = win_features(ref_file, model.f_rot, model.t_from, model.t_to, model.win, model.step);
        Lr = median(20*log10(Wr(:,1:4) + 1e-9), 1);
    end
    F  = make_feat(L, model.set, Lr);
    Xn = (F - model.mu) ./ model.sd;
    p  = zeros(size(Xn, 1), 1);
    for s = 1:numel(model.nets)
        o = model.nets{s}(Xn');
        p = p + o(2,:)' / numel(model.nets);
    end
    pm = mean(p);
end