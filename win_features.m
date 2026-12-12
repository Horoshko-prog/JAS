function [W, fs_real] = win_features(filename, f_rot, t_from, t_to, win, step)
% W(:,1:3) = амплітуди 1X, 2X, 3X, м/с^2 (корінь із суми квадратів по осях x,y,z)
% W(:,4)   = шум, м/с^2 (RMS залишку після вилучення 1X, 2X, 3X по трьох осях)
% W(:,5)   = знайдена частота 1X, Гц
% За Fs ~ 125 Гц гармоніки 2X і 3X потрапляють у спектр як аліаси (~11 і ~45 Гц);
% підгонка на справжніх частотах k*f це враховує.
    data = rmmissing(readmatrix(filename));
    [t, iu] = unique(data(:,1));
    X  = data(iu, 2:4);
    ok = (t >= t_from) & (t <= t_to);
    t  = t(ok);
    X  = X(ok, :);
    fs_real = 1 / mean(diff(t));

    W = zeros(0, 5);
    s = t(1);
    while s + win <= t(end)
        m  = (t >= s) & (t < s + win);
        tt = t(m) - s;
        S  = X(m, :);
        best = -1;
        for f = f_rot + (-0.6:0.05:0.6)           % точна частота (обороти дрейфують)
            D = [cos(2*pi*f*tt),   sin(2*pi*f*tt), ...
                 cos(4*pi*f*tt),   sin(4*pi*f*tt), ...
                 cos(6*pi*f*tt),   sin(6*pi*f*tt), ones(size(tt))];
            c  = D \ S;                            % 7x3: стовпці = осі x, y, z
            A1 = sqrt(sum(c(1,:).^2 + c(2,:).^2));
            if A1 > best
                best = A1;
                A2 = sqrt(sum(c(3,:).^2 + c(4,:).^2));
                A3 = sqrt(sum(c(5,:).^2 + c(6,:).^2));
                nz = sqrt(sum(mean((S - D*c).^2, 1)));
                fb = f;
            end
        end
        W(end+1, :) = [best, A2, A3, nz, fb]; %#ok<AGROW>
        s = s + step;
    end
end