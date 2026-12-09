function g = il_rgb2gray(img)
%IL_RGB2GRAY Convert an RGB image (double, 0-255) to grayscale.
%   Keeps the 0-255 range, unlike rgb2gray on double input.
if size(img, 3) == 3
    g = 0.299 * img(:, :, 1) + 0.587 * img(:, :, 2) + 0.114 * img(:, :, 3);
else
    g = img;
end
end
