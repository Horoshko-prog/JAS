function [ri, yt, pm] = rec_level(y, wr, p)
    ok = ~isnan(p);
    ri = unique(wr(ok));
    yt = zeros(numel(ri), 1);
    pm = zeros(numel(ri), 1);
    for k = 1:numel(ri)
        m = (wr == ri(k)) & ok;
        yt(k) = y(find(m, 1));
        pm(k) = mean(p(m));
    end
end