function h = bow_histogram(desc, vocab)
%BOW_HISTOGRAM Bag-of-words histogram of one video's descriptors.
%   Each descriptor is assigned to its nearest visual word. The histogram
%   is L1-normalised and square-rooted (Hellinger mapping), which makes a
%   linear classifier behave like one with a histogram-friendly kernel.
h = zeros(1, size(vocab, 1));
if ~isempty(desc)
    words = knnsearch(vocab, double(desc));
    h = accumarray(words, 1, [size(vocab, 1), 1])';
    h = h / sum(h);
end
h = sqrt(h);
end
