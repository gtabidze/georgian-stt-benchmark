"""Exploratory Georgian cardinal verbalizer (0..999,999) used only for a digit-neutral sensitivity check.

Fixed 2026-12-30: -და- restored for 21-29, 41-49, 61-69, 81-89 (and every compound built from them).
See analysis/numwords_bugfix_20261230.md. Tests: analysis/test_ka_numwords.py.
"""
U = ['ნოლი','ერთი','ორი','სამი','ოთხი','ხუთი','ექვსი','შვიდი','რვა','ცხრა']
TEENS = {10:'ათი',11:'თერთმეტი',12:'თორმეტი',13:'ცამეტი',14:'თოთხმეტი',15:'თხუთმეტი',16:'თექვსმეტი',17:'ჩვიდმეტი',18:'თვრამეტი',19:'ცხრამეტი'}
TW = {2:'ოც',3:'ოც',4:'ორმოც',5:'ორმოც',6:'სამოც',7:'სამოც',8:'ოთხმოც',9:'ოთხმოც'}
HUND = {1:'ას',2:'ორას',3:'სამას',4:'ოთხას',5:'ხუთას',6:'ექვსას',7:'შვიდას',8:'რვაას',9:'ცხრაას'}

def under100(n):
    if n < 10: return U[n]
    if n < 20: return TEENS[n]
    # FIXED 2026-12-30: Georgian is vigesimal (base 20). Every 20-block takes -და- before
    # 1..19, including the "even" tens: 21 = ოცდაერთი (not "ოცერთი"), 27 = ოცდაშვიდი,
    # 45 = ორმოცდახუთი, 66 = სამოცდაექვსი, 88 = ოთხმოცდარვა.
    # The previous version dropped -და- for 21-29, 41-49, 61-69 and 81-89.
    t, _ = divmod(n, 10)
    base_t = t if t % 2 == 0 else t - 1
    within = n - base_t * 10  # 0..19
    if within == 0: return TW[base_t] + 'ი'
    if within < 10: return TW[base_t] + 'და' + U[within]
    if within == 10: return TW[base_t] + 'დაათი'
    return TW[base_t] + 'და' + TEENS[within]

def under1000(n):
    if n < 100: return under100(n)
    h, r = divmod(n, 100)
    if r == 0: return 'ასი' if h == 1 else HUND[h] + 'ი'
    return ('ას' if h == 1 else HUND[h]) + ' ' + under100(r)

def cardinal(n):
    if n < 1000: return under1000(n)
    th, r = divmod(n, 1000)
    if th == 1:
        head = 'ათასი' if r == 0 else 'ათას'
    else:
        head = under1000(th) + (' ათასი' if r == 0 else ' ათას')
    return head + ('' if r == 0 else ' ' + under1000(r))

if __name__ == '__main__':
    for n in [0,5,11,15,17,20,21,30,35,40,66,80,99,100,101,115,400,800,802,900,1000,1300,1800,1966,2005,2011,2017,6000,30000,330000]:
        print(n, cardinal(n))
