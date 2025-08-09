function C = check(filename1, filename2)
    A = dlmread(filename1, ' ', 1, 0);
    B = dlmread(filename2, ' ', 1, 0);
    
    C = A * B;
end
