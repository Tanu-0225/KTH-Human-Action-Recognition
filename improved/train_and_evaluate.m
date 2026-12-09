%TRAIN_AND_EVALUATE Bag-of-words training and accuracy on unseen people.
%
%   Run extract_all first. Uses the same split as the original version:
%   the vocabulary and classifiers only ever see the training persons, and
%   the nine test persons are used once, for the final numbers.
%
%   Two classifiers are compared:
%     - KNN, the classifier the original project used
%     - a linear SVM, the usual choice for bag-of-words features

cfg = improved_config();
load(cfg.stipCache, 'desc', 'labels', 'person');
isTrain = ismember(person, cfg.trainPersons);
isTest = ismember(person, cfg.testPersons);
rng(42);

% 1. Visual vocabulary from a sample of training descriptors
trainDesc = vertcat(desc{isTrain});
sample = trainDesc(randperm(size(trainDesc, 1), min(cfg.vocabSamples, size(trainDesc, 1))), :);
fprintf('k-means: %d words from %d of %d training descriptors...\n', ...
    cfg.vocabSize, size(sample, 1), size(trainDesc, 1));
tic
[~, vocab] = kmeans(double(sample), cfg.vocabSize, 'MaxIter', 200, 'Replicates', 1, ...
    'Start', 'plus', 'Options', statset('UseParallel', true));
fprintf('  done in %.1f minutes\n', toc / 60);

% 2. One histogram per video
X = zeros(numel(desc), cfg.vocabSize);
parfor i = 1:numel(desc)
    X(i, :) = bow_histogram(desc{i}, vocab);
end
Y = labels(:);

% 3. Classifiers, trained on the training persons only
knn = fitcknn(X(isTrain, :), Y(isTrain), 'NumNeighbors', 5, 'Distance', 'euclidean');
svm = fitcecoc(X(isTrain, :), Y(isTrain), 'Learners', templateSVM('KernelFunction', 'linear'));

% 4. Test
results = struct();
for c = {'knn', 'svm'}
    model = eval(c{1});
    pred = predict(model, X(isTest, :));
    results.(c{1}).pred = pred;
    results.(c{1}).acc = mean(pred == Y(isTest));
end
fprintf('\nTest persons: %s (%d videos)\n', mat2str(cfg.testPersons), sum(isTest));
fprintf('KNN (k = 5): %.1f%%\n', 100 * results.knn.acc);
fprintf('Linear SVM:  %.1f%%\n', 100 * results.svm.acc);

% 5. Save model and figures
classNames = cfg.classNames;
save(cfg.bowFile, 'vocab', 'svm', 'knn', 'classNames');
if ~isfolder(cfg.resultsDir)
    mkdir(cfg.resultsDir);
end
truth = categorical(cfg.classNames(Y(isTest)), cfg.classNames);
guess = categorical(cfg.classNames(results.svm.pred), cfg.classNames);
fig = figure('Visible', 'off', 'Position', [100 100 700 560]);
confusionchart(truth, guess, 'Title', sprintf('Improved version, KTH test set, accuracy %.1f%%', ...
    100 * results.svm.acc), 'RowSummary', 'row-normalized');
exportgraphics(fig, fullfile(cfg.resultsDir, 'confusion_matrix.png'), 'Resolution', 150);
close(fig);
writelines({sprintf('KNN (k = 5): %.1f%%', 100 * results.knn.acc), ...
    sprintf('Linear SVM:  %.1f%%', 100 * results.svm.acc), ...
    sprintf('%d test videos, persons %s', sum(isTest), mat2str(cfg.testPersons))}, ...
    fullfile(cfg.resultsDir, 'accuracy.txt'));
fprintf('Saved model to %s and results to %s\n', cfg.bowFile, cfg.resultsDir);
