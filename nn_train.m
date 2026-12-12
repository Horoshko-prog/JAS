%% nn_train.m  -  норма vs дисбаланс (MLP) з валідацією
%  1) ознаки з амплітуд 1X, 2X, 3X по осях x, y, z (підгонка синусоїди), а не з
%     модуля трьох осей, який «вбиває» 1X;
%  2) вікна одного запису НЕ потрапляють одночасно в навчання і тест: тестується
%     цілий сеанс (або запис), якого мережа не бачила;
%  3) три набори ознак порівнюються на однаковій валідації, береться найкращий;
%  4) є проста базова модель (поріг за однією ознакою) для порівняння;
%  5) мережа зберігається у nn_model.mat, нові записи класифікує predict_file().
% Логіку перевірено на синтетичних даних у Python; у MATLAB скрипт не запускався,
% тож спершу прогоніть його як є і надішліть вивід, якщо буде помилка.
%
% ПРОТОКОЛ ЗАПИСІВ (мінімум, щоб мережа мала шанс):
%  - Сеанс = записи без переклеювання телефона і без зняття гвинта.
%  - У кожному сеансі першим іде еталон норми, далі ще 1-2 перезапуски норми,
%    потім 3+ записи з масою на різних кутах (0/120/240).
%  - Сеансів щонайменше 3. Кожен запис 30 с на сталих обертах.
%  - Маса має давати відгук B не менший за 2 x амплітуду норми, інакше на деяких
%    кутах вібрація не зростає і запис фізично не відрізняється від норми.
%  - Один файл = один запис (test_blind.csv не має бути копією іншого файлу).
clear; clc;

%% ---- ПАРАМЕТРИ ----
f_rot  = 56.85;          % Гц (UT372: об/хв / 60)
t_from = 5;  t_to = 30;  % інтервал аналізу, с
win    = 4;  step = 2;   % вікно і крок, с
hid    = 6;              % нейронів у прихованому шарі (даних мало, мережа мала)
nEns   = 5;              % скільки мереж усереднювати
cvmode = 'session';      % 'session' (тест = цілий сеанс) або 'record' (тест = один запис)

% файл | сеанс | клас (0 норма, 1 дисбаланс) | маса, г | кут, град
% ВИПРАВТЕ ПІД СВОЇ ЗАПИСИ. У кожному сеансі першим має стояти запис норми.
rec = { ...
  'norma10.csv',       1, 0, 0,     NaN; ...
  'norma11.csv',       1, 0, 0,     NaN; ...
  'disbalance10.csv',  1, 1, 0.008, 0;   ...
  'disbalance11.csv',  1, 1, 0.016, 120;   ...
  'disbalance12.csv',  1, 1, 0.044, 240;   ...
  'norma20.csv',      2, 0, 0,     NaN; ...
  'norma21.csv',      2, 0, 0,     NaN; ...
  'disbalance20.csv', 2, 1, 0.008, 0; ...
  'disbalance21.csv', 2, 1, 0.016, 120; ...
  'disbalance22.csv', 2, 1, 0.044, 240; ...
  'norma30.csv',      3, 0, 0,     NaN; ...
  'norma31.csv',      3, 0, 0,     NaN; ...
  'disbalance30.csv', 3, 1, 0.008, 0; ...
  'disbalance31.csv', 3, 1, 0.016, 120; ...
  'disbalance32.csv', 3, 1, 0.044, 240 };

%% ---- ОЗНАКИ ПО ВІКНАХ ----
nrec = size(rec, 1);
sess = cell2mat(rec(:,2));
cls  = cell2mat(rec(:,3));
Wc   = cell(nrec, 1);
for i = 1:nrec
    [Wc{i}, fsr] = win_features(rec{i,1}, f_rot, t_from, t_to, win, step);
    fprintf('%-16s сеанс %d, клас %d, Fs = %.1f Гц, вікон: %d\n', ...
            rec{i,1}, sess(i), cls(i), fsr, size(Wc{i},1));
end
if sum(cls==0) < 2 || sum(cls==1) < 2
    warning('Потрібно щонайменше 2 записи кожного класу (краще 6 і більше).');
end

%% ---- ПОРІВНЯННЯ НАБОРІВ ОЗНАК (валідація на записах/сеансах, яких мережа не бачила) ----
sets    = {'abs', 'rel', 'delta'};
summary = nan(numel(sets), 3);      % вікна NN | записи NN | записи (базовий поріг)
RES     = cell(numel(sets), 1);
for si = 1:numel(sets)
    [X, y, wr, ws] = build_set(Wc, sess, cls, sets{si});
    if numel(unique(y)) < 2
        fprintf('\nНабір %s неможливий: немає обох класів (для delta потрібні ще записи норми, крім еталонів).\n', sets{si});
        continue;
    end
    [pNN, pBL] = run_cv(X, y, wr, ws, cvmode, hid, nEns);
    ok = ~isnan(pNN);
    if ~any(ok), continue; end
    [ri, yt, pm] = rec_level(y, wr, pNN);
    [~,  ~,  pb] = rec_level(y, wr, pBL);
    summary(si,1) = mean((pNN(ok) > 0.5) == (y(ok) == 1));
    summary(si,2) = mean((pm > 0.5) == (yt == 1));
    summary(si,3) = mean((pb > 0.5) == (yt == 1));
    RES{si} = struct('X', X, 'y', y, 'wr', wr, 'pNN', pNN);
end

fprintf('\n=== Валідація (тест = записи/сеанси, яких мережа не бачила; режим: %s) ===\n', cvmode);
fprintf('%-8s %12s %12s %16s\n', 'набір', 'вікна, NN', 'записи, NN', 'записи, поріг');
for si = 1:numel(sets)
    fprintf('%-8s %11.1f%% %11.1f%% %15.1f%%\n', sets{si}, ...
            100*summary(si,1), 100*summary(si,2), 100*summary(si,3));
end
% abs: рівні 1X,2X,3X,шум (дБ); rel: 1X відносно 3X, 2X і шуму; delta: відносно еталона сеансу

if all(isnan(summary(:,2)))
    error('Жоден набір не вдалося провалідувати: додайте записи (див. протокол угорі).');
end
[~, best] = max(summary(:,2) + 0.01*summary(:,1));   % NaN ігноруються

%% ---- ДЕТАЛІ ДЛЯ НАЙКРАЩОГО НАБОРУ ----
R = RES{best};
[ri, yt, pm] = rec_level(R.y, R.wr, R.pNN);
fprintf('\n=== Найкращий набір: %s ===\n', sets{best});
fprintf('%-16s %6s %6s %10s %10s %9s\n', 'файл', 'сеанс', 'клас', 'ознака1,дБ', 'P(дисб.)', 'рішення');
for k = 1:numel(ri)
    i = ri(k);
    if pm(k) > 0.5, dec = 'дисбаланс'; else, dec = 'норма'; end
    if (pm(k) > 0.5) ~= (yt(k) == 1), mark = '  <-- ПОМИЛКА'; else, mark = ''; end
    fprintf('%-16s %6d %6d %10.1f %9.1f%% %9s%s\n', rec{i,1}, sess(i), yt(k), ...
            median(R.X(R.wr == i, 1)), 100*pm(k), dec, mark);
end
% Для набору delta: запис класу 1 з «ознака1» менше +3 дБ - мітка сумнівна
% (маса не збільшила вібрацію, а то й зменшила; це не дисбаланс, а компенсація).

Mr = metrics(yt, double(pm > 0.5));
okw = ~isnan(R.pNN);
Mw = metrics(R.y(okw), double(R.pNN(okw) > 0.5));
nOK = sum((pm > 0.5) == (yt == 1));
ci  = wilson(nOK, numel(yt));
fprintf('\nПо записах (%d): accuracy %.1f%% [95%% ДІ %.0f-%.0f%%], precision %.2f, recall %.2f, F1 %.2f\n', ...
        numel(yt), 100*Mr.acc, 100*ci(1), 100*ci(2), Mr.P, Mr.R, Mr.F1);
fprintf('По вікнах  (%d): accuracy %.1f%%, precision %.2f, recall %.2f, F1 %.2f\n', ...
        sum(okw), 100*Mw.acc, Mw.P, Mw.R, Mw.F1);
fprintf('Матриця по записах (рядки: факт норма/дисбаланс; стовпці: прогноз норма/дисбаланс):\n');
disp(Mr.C);
if Mr.acc < 0.8
    fprintf(['\nУВАГА: точність по записах менша за 80%%. Це означає, що ознаки не розділяють\n' ...
             'класи між записами (повторюваність стенда, малий відгук на масу, компенсуючі кути).\n' ...
             'Збільшувати мережу не варто: повторіть запис за протоколом угорі і перевірте\n' ...
             'записи скриптом nn_diagnostics.m.\n']);
end

%% ---- ФІНАЛЬНА МЕРЕЖА НА ВСІХ ДАНИХ ----
[X, y] = build_set(Wc, sess, cls, sets{best});
mu = mean(X, 1);
sd = std(X, 0, 1) + 1e-9;
Xn = (X - mu) ./ sd;
nets = cell(nEns, 1);
for s = 1:nEns
    nets{s} = train_net(Xn, y, hid, 100 + s);
end
model = struct('set', sets{best}, 'mu', mu, 'sd', sd, 'nets', {nets}, ...
               'f_rot', f_rot, 't_from', t_from, 't_to', t_to, 'win', win, 'step', step);
save('nn_model.mat', 'model');
fprintf('\nМодель збережено в nn_model.mat. Новий запис:\n');
fprintf('  [p, pm] = predict_file(''новий.csv'', model, ''norma.csv'');\n');
fprintf('  (третій аргумент - еталон норми цього ж сеансу, потрібен лише для набору delta)\n');



%Перевірка роботи нейромережі
load nn_model.mat
[p, pm] = predict_file('test_blind.csv', model);
fprintf('Ймовірність дисбалансу = %.1f%%\n',100*pm);





% Побудова ROC
[Xroc,Yroc,~,AUC] = perfcurve(yt,pm,1);
figure
plot(Xroc,Yroc,'LineWidth',2)
grid on
xlabel('False positive rate')
ylabel('True positive rate')
title(sprintf('ROC curve, AUC = %.3f',AUC))




%Матриця помилок мережі Confusion Matrix
% Прогнози
yh = double(pm > 0.5);

% Видалити NaN, якщо є
ok = ~isnan(pm) & ~isnan(yt);

yt2 = categorical(yt(ok));
yh2 = categorical(yh(ok));

figure
cm = confusionchart(yt2,yh2);

cm.Title = 'Confusion Matrix';
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
