import pandas as pd

for matcher in ['sift', 'superpoint', 'superpoint_nndr']:
    df = pd.read_csv(f'results/sfm/{matcher}/conventional/matches.csv')

    new = df[df['image2'].str.startswith('new/')]
    old = df[df['image2'].str.startswith('old/')]

    print(f'\n========== {matcher} ==========')

    for name, group in [('NEW-NEW', new), ('NEW-OLD', old)]:
        print(f'\n{name}')
        print(f'Raw matches: {group.matches.sum()}')
        print(f'Inliers E: {group.inliers_E.sum()}')
        print(f'Media matches: {group.matches.mean():.2f}')
        print(f'Media inliers: {group.inliers_E.mean():.2f}')
        print(f'Pares con >= 8 inliers: {(group.inliers_E >= 8).sum()}')
        print(f'Pares con >= 30 inliers: {(group.inliers_E >= 30).sum()}')

        print(group.nlargest(5, 'inliers_E').to_string(index=False))
