function ci = wilson(k, n)
    z = 1.96;  ph = k / n;
    den = 1 + z^2/n;
    c = (ph + z^2/(2*n)) / den;
    h = z * sqrt(ph*(1-ph)/n + z^2/(4*n^2)) / den;
    ci = [max(c - h, 0), min(c + h, 1)];
end
