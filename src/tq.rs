//! The triangle-quadrangle bound (TQ, Theorem 5.3 of Micaletto and Nigrelli) of the lazy measure, in exact
//! integers: for an edge (i, j) with a = d_i <= b = d_j, masses are scaled by L = (a + 1)(b + 1), and
//! 1 - W_up / L <= kappa <= 1 - W_lo / L, W_up the cost of the greedy plan of (iv) and W_lo = 2 tau - eta' + D_3.
//! It reads the lists of i, j, U_i and C only, and gives bit for bit the integers of `tqbound.tq_lazy`.
//! Also Balanced Forman curvature (Topping et al., Definition 1), with the reads that it needs, for comparison.
use crate::Graph;

#[derive(Default)]
pub struct TqWs {
    stamp: Vec<u32>,
    tag: Vec<u8>,
    lidx: Vec<u32>,
    epoch: u32,
    ui: Vec<usize>,
    uj: Vec<usize>,
    cc: Vec<usize>,
    hp: Vec<usize>,
    hy: Vec<usize>,
    uup: Vec<usize>,
    uux: Vec<usize>,
    xcp: Vec<usize>,
    xck: Vec<usize>,
    kyp: Vec<usize>,
    kyy: Vec<usize>,
    kxp: Vec<usize>,
    kxx: Vec<usize>,
    cur: Vec<usize>,
    dhi: Vec<i64>,
    dhj: Vec<i64>,
    dcu: Vec<i64>,
    dcj: Vec<i64>,
    nout: Vec<i64>,
    resx: Vec<i64>,
    resy: Vec<i64>,
    resk: Vec<i64>,
    order: Vec<usize>,
    cnt: Vec<usize>,
    bady: Vec<u8>,
    gptr: Vec<usize>,
    gadj: Vec<usize>,
    gdeg: Vec<usize>,
    comp: Vec<i64>,
    queue: Vec<usize>,
    capv: Vec<i64>,
    hits: Vec<i64>,
}

impl TqWs {
    pub fn new(n: usize) -> Self {
        TqWs { stamp: vec![0; n], tag: vec![0; n], lidx: vec![0; n], hits: vec![0; n], ..Default::default() }
    }

    fn tick(&mut self) -> u32 {
        if self.epoch == u32::MAX {
            self.stamp.fill(0);
            self.epoch = 0;
        }
        self.epoch += 1;
        self.epoch
    }

    /// (L, W_up, W_lo) of the edge (u, v).
    pub fn lazy(&mut self, g: &Graph, u: usize, v: usize) -> (i64, i64, i64) {
        let (i, j) = if g.deg(u) <= g.deg(v) { (u, v) } else { (v, u) };
        let (a, b) = (g.deg(i), g.deg(j));
        let (l, wi, wj, dd) = ((a + 1) * (b + 1), b + 1, a + 1, b - a);
        let ep = self.tick();
        self.stamp[i] = ep;
        self.tag[i] = 4;
        self.stamp[j] = ep;
        self.tag[j] = 5;
        // ---------- merge: U_i, U_j, C
        self.ui.clear();
        self.uj.clear();
        self.cc.clear();
        let (mut p, pe, mut q, qe) = (g.lo(i), g.hi(i), g.lo(j), g.hi(j));
        while p < pe || q < qe {
            if q >= qe || (p < pe && g.indices[p] < g.indices[q]) {
                let w = g.at(p);
                if w != j {
                    self.lidx[w] = self.ui.len() as u32;
                    self.ui.push(w);
                    self.stamp[w] = ep;
                    self.tag[w] = 1;
                }
                p += 1;
            } else if p >= pe || g.indices[q] < g.indices[p] {
                let w = g.at(q);
                if w != i {
                    self.lidx[w] = self.uj.len() as u32;
                    self.uj.push(w);
                    self.stamp[w] = ep;
                    self.tag[w] = 2;
                }
                q += 1;
            } else {
                let w = g.at(p);
                self.lidx[w] = self.cc.len() as u32;
                self.cc.push(w);
                self.stamp[w] = ep;
                self.tag[w] = 3;
                p += 1;
                q += 1;
            }
        }
        let (nx, ny, t) = (self.ui.len(), self.uj.len(), self.cc.len());
        // ---------- scan A: lists of U_i
        self.hp.clear();
        self.hy.clear();
        self.uup.clear();
        self.uux.clear();
        self.xcp.clear();
        self.xck.clear();
        self.dhi.clear();
        self.dhi.resize(nx, 0);
        self.nout.clear();
        self.nout.resize(nx, 0);
        for xx in 0..nx {
            let x = self.ui[xx];
            self.hp.push(self.hy.len());
            self.uup.push(self.uux.len());
            self.xcp.push(self.xck.len());
            for f in g.lo(x)..g.hi(x) {
                let w = g.at(f);
                if self.stamp[w] == ep {
                    match self.tag[w] {
                        2 => {
                            self.hy.push(self.lidx[w] as usize);
                            self.dhi[xx] += 1;
                        }
                        1 => self.uux.push(self.lidx[w] as usize),
                        3 => self.xck.push(self.lidx[w] as usize),
                        _ => {}
                    }
                } else {
                    self.nout[xx] += 1;
                }
            }
        }
        self.hp.push(self.hy.len());
        self.uup.push(self.uux.len());
        self.xcp.push(self.xck.len());
        self.dhj.clear();
        self.dhj.resize(ny, 0);
        self.dcj.clear();
        self.dcj.resize(ny, 0);
        self.bady.clear();
        self.bady.resize(ny, 0);
        for f in 0..self.hy.len() {
            self.dhj[self.hy[f]] += 1;
        }
        // ---------- scan B: lists of C
        self.kyp.clear();
        self.kyy.clear();
        self.dcu.clear();
        self.dcu.resize(t, 0);
        for kk in 0..t {
            let k = self.cc[kk];
            self.kyp.push(self.kyy.len());
            for f in g.lo(k)..g.hi(k) {
                let w = g.at(f);
                if self.stamp[w] == ep && self.tag[w] == 2 {
                    let y = self.lidx[w] as usize;
                    self.kyy.push(y);
                    self.dcu[kk] += 1;
                    self.dcj[y] += 1;
                }
            }
        }
        self.kyp.push(self.kyy.len());
        self.kxp.clear();
        self.kxp.resize(t + 1, 0);
        for f in 0..self.xck.len() {
            self.kxp[self.xck[f] + 1] += 1;
        }
        for kk in 0..t {
            self.kxp[kk + 1] += self.kxp[kk];
        }
        self.cur.clear();
        self.cur.extend_from_slice(&self.kxp[..t]);
        self.kxx.clear();
        self.kxx.resize(self.xck.len(), 0);
        for xx in 0..nx {
            for f in self.xcp[xx]..self.xcp[xx + 1] {
                let kk = self.xck[f];
                self.kxx[self.cur[kk]] = xx;
                self.cur[kk] += 1;
            }
        }
        let tau = ny as i64 * wj;
        // ---------- lower end: the greedy plan
        self.resx.clear();
        self.resx.resize(nx, wi);
        self.resy.clear();
        self.resy.resize(ny, wj);
        self.resk.clear();
        self.resk.resize(t, dd);
        let mut cost: i64 = 0;
        // cross edges, vertices of small H-degree first (cost 1)
        self.cnt.clear();
        self.cnt.resize(ny + 2, 0);
        for xx in 0..nx {
            self.cnt[self.dhi[xx] as usize] += 1;
        }
        let mut acc = 0usize;
        for z in 0..=ny {
            let c0 = self.cnt[z];
            self.cnt[z] = acc;
            acc += c0;
        }
        self.order.clear();
        self.order.resize(nx.max(t), 0);
        for xx in 0..nx {
            let z = self.dhi[xx] as usize;
            self.order[self.cnt[z]] = xx;
            self.cnt[z] += 1;
        }
        for idx in 0..nx {
            let xx = self.order[idx];
            for f in self.hp[xx]..self.hp[xx + 1] {
                let yy = self.hy[f];
                let s = self.resx[xx].min(self.resy[yy]);
                if s > 0 {
                    self.resx[xx] -= s;
                    self.resy[yy] -= s;
                    cost += s;
                    if self.resx[xx] == 0 {
                        break;
                    }
                }
            }
        }
        // common neighbors with fallback 2 (not adjacent to all of U_j), along their edges (cost 1),
        // those with fewer edges into U_j first
        if dd > 0 {
            for z in 0..ny + 2 {
                self.cnt[z] = 0;
            }
            for kk in 0..t {
                self.cnt[self.dcu[kk] as usize + 1] += 1;
            }
            for z in 0..=ny {
                self.cnt[z + 1] += self.cnt[z];
            }
            for kk in 0..t {
                let z = self.dcu[kk] as usize;
                self.order[self.cnt[z]] = kk;
                self.cnt[z] += 1;
            }
            for idx in 0..t {
                let kk = self.order[idx];
                if self.dcu[kk] == ny as i64 {
                    continue;
                }
                for f in self.kyp[kk]..self.kyp[kk + 1] {
                    let yy = self.kyy[f];
                    let s = self.resk[kk].min(self.resy[yy]);
                    if s > 0 {
                        self.resk[kk] -= s;
                        self.resy[yy] -= s;
                        cost += s;
                        if self.resk[kk] == 0 {
                            break;
                        }
                    }
                }
            }
        }
        // detours of length two through a common neighbor or a vertex of U_i (cost 2)
        for kk in 0..t {
            let (mut pa, pb, mut qa, qb) = (self.kxp[kk], self.kxp[kk + 1], self.kyp[kk], self.kyp[kk + 1]);
            while pa < pb && qa < qb {
                let (xx, yy) = (self.kxx[pa], self.kyy[qa]);
                let s = self.resx[xx].min(self.resy[yy]);
                if s > 0 {
                    self.resx[xx] -= s;
                    self.resy[yy] -= s;
                    cost += 2 * s;
                }
                if self.resx[xx] == 0 {
                    pa += 1;
                }
                if self.resy[yy] == 0 {
                    qa += 1;
                }
            }
        }
        for xp in 0..nx {
            if self.dhi[xp] == 0 {
                continue;
            }
            let (mut pa, pb, mut qa, qb) = (self.uup[xp], self.uup[xp + 1], self.hp[xp], self.hp[xp + 1]);
            while pa < pb && qa < qb {
                let (xx, yy) = (self.uux[pa], self.hy[qa]);
                let s = self.resx[xx].min(self.resy[yy]);
                if s > 0 {
                    self.resx[xx] -= s;
                    self.resy[yy] -= s;
                    cost += 2 * s;
                }
                if self.resx[xx] == 0 {
                    pa += 1;
                }
                if self.resy[yy] == 0 {
                    qa += 1;
                }
            }
        }
        // what remains: fallback-1 suppliers at cost 1, the rest of S at cost 2, the rest of U_i at cost 3
        let mut rem_y: i64 = self.resy.iter().sum();
        let mut s1 = dd;
        if dd > 0 {
            for kk in 0..t {
                if self.dcu[kk] == ny as i64 {
                    s1 += self.resk[kk];
                }
            }
        }
        if s1 > rem_y {
            s1 = rem_y;
        }
        cost += s1;
        rem_y -= s1;
        let mut rest_s = dd + dd - s1 + self.resk.iter().sum::<i64>();
        if rest_s > rem_y {
            rest_s = rem_y;
        }
        cost += 2 * rest_s;
        rem_y -= rest_s;
        cost += 3 * rem_y;
        let w_up = cost;
        // ---------- upper end: eta' and D3
        let mut eta = dd; // the term at i and j: F_ij = 0, O_i = 0, O_j = tau >= Delta
        let nn = nx + t + ny;
        self.gdeg.clear();
        self.gdeg.resize(nn + 1, 0);
        for xx in 0..nx {
            for f in self.hp[xx]..self.hp[xx + 1] {
                self.gdeg[xx] += 1;
                self.gdeg[nx + t + self.hy[f]] += 1;
            }
        }
        if dd > 0 {
            for kk in 0..t {
                for f in self.kyp[kk]..self.kyp[kk + 1] {
                    self.gdeg[nx + kk] += 1;
                    self.gdeg[nx + t + self.kyy[f]] += 1;
                }
            }
        }
        self.gptr.clear();
        self.gptr.resize(nn + 1, 0);
        for z in 0..nn {
            self.gptr[z + 1] = self.gptr[z] + self.gdeg[z];
        }
        self.cur.clear();
        self.cur.extend_from_slice(&self.gptr[..nn]);
        self.gadj.clear();
        self.gadj.resize(self.gptr[nn], 0);
        for xx in 0..nx {
            for f in self.hp[xx]..self.hp[xx + 1] {
                let o = nx + t + self.hy[f];
                self.gadj[self.cur[xx]] = o;
                self.cur[xx] += 1;
                self.gadj[self.cur[o]] = xx;
                self.cur[o] += 1;
            }
        }
        if dd > 0 {
            for kk in 0..t {
                let me = nx + kk;
                for f in self.kyp[kk]..self.kyp[kk + 1] {
                    let o = nx + t + self.kyy[f];
                    self.gadj[self.cur[me]] = o;
                    self.cur[me] += 1;
                    self.gadj[self.cur[o]] = me;
                    self.cur[o] += 1;
                }
            }
        }
        // capped supply of x and k, capped demand of y (all neighbors, j included)
        self.capv.clear();
        self.capv.resize(nn, 0);
        for xx in 0..nx {
            self.capv[xx] = wi.min(self.dhi[xx] * wj);
        }
        for kk in 0..t {
            self.capv[nx + kk] = dd.min(self.dcu[kk] * wj);
        }
        for yy in 0..ny {
            self.capv[nx + t + yy] = wj.min(self.dhj[yy] * wi + self.dcj[yy] * dd + dd);
        }
        self.comp.clear();
        self.comp.resize(nn, -1);
        self.queue.clear();
        self.queue.resize(nn, 0);
        for z0 in 0..nn {
            if self.comp[z0] >= 0 || self.gptr[z0 + 1] == self.gptr[z0] {
                continue;
            }
            let (mut head, mut tail) = (0usize, 0usize);
            self.queue[tail] = z0;
            tail += 1;
            self.comp[z0] = z0 as i64;
            let (mut ss, mut sd) = (0i64, 0i64);
            while head < tail {
                let z = self.queue[head];
                head += 1;
                if z < nx + t {
                    ss += self.capv[z];
                } else {
                    sd += self.capv[z];
                }
                for f in self.gptr[z]..self.gptr[z + 1] {
                    let o = self.gadj[f];
                    if self.comp[o] < 0 {
                        self.comp[o] = z0 as i64;
                        self.queue[tail] = o;
                        tail += 1;
                    }
                }
            }
            eta += ss.min(sd);
        }
        // D_3, the mass that must travel distance 3
        let mut nx3: i64 = 0;
        for xx in 0..nx {
            if self.dhi[xx] == 0 && self.nout[xx] == 0 {
                let mut ok = true;
                for f in self.xcp[xx]..self.xcp[xx + 1] {
                    if self.dcu[self.xck[f]] > 0 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for f in self.uup[xx]..self.uup[xx + 1] {
                        if self.dhi[self.uux[f]] > 0 {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    nx3 += 1;
                }
            }
        }
        for kk in 0..t {
            if self.kxp[kk + 1] > self.kxp[kk] {
                for f in self.kyp[kk]..self.kyp[kk + 1] {
                    self.bady[self.kyy[f]] = 1;
                }
            }
        }
        let mut ny3: i64 = 0;
        for yy in 0..ny {
            if self.dhj[yy] == 0 && self.bady[yy] == 0 && g.deg(self.uj[yy]) == 1 + self.dcj[yy] {
                ny3 += 1;
            }
        }
        let mut d3 = nx3 * wi;
        let y3 = ny3 * wj - (2 + t as i64) * dd;
        if y3 > d3 {
            d3 = y3;
        }
        (l, w_up, 2 * tau - eta + d3)
    }

    /// Balanced Forman curvature of the edge (u, v): the merge of the lists of i and j and one pass over the
    /// lists of U_i, as `tqbound.bf` (the same floating-point operations, in the same order).
    pub fn bf(&mut self, g: &Graph, u: usize, v: usize) -> f64 {
        let (i, j) = if g.deg(u) <= g.deg(v) { (u, v) } else { (v, u) };
        let (a, b) = (g.deg(i), g.deg(j));
        let ep = self.tick();
        let (mut p, pe, mut q, qe) = (g.lo(i), g.hi(i), g.lo(j), g.hi(j));
        let mut t: i64 = 0;
        while p < pe || q < qe {
            if q >= qe || (p < pe && g.indices[p] < g.indices[q]) {
                let w = g.at(p);
                if w != j {
                    self.stamp[w] = ep;
                    self.tag[w] = 1;
                    self.hits[w] = 0;
                }
                p += 1;
            } else if p >= pe || g.indices[q] < g.indices[p] {
                let w = g.at(q);
                if w != i {
                    self.stamp[w] = ep;
                    self.tag[w] = 2;
                    self.hits[w] = 0;
                }
                q += 1;
            } else {
                t += 1;
                p += 1;
                q += 1;
            }
        }
        let (mut nxi, mut gmax) = (0i64, 0i64);
        for f in g.lo(i)..g.hi(i) {
            let x = g.at(f);
            if self.stamp[x] != ep || self.tag[x] != 1 {
                continue;
            }
            let mut h = 0i64;
            for e in g.lo(x)..g.hi(x) {
                let w = g.at(e);
                if self.stamp[w] == ep && self.tag[w] == 2 {
                    h += 1;
                    self.hits[w] += 1;
                }
            }
            if h > 0 {
                nxi += 1;
            }
            if h > gmax {
                gmax = h;
            }
        }
        let mut nxj = 0i64;
        for f in g.lo(j)..g.hi(j) {
            let y = g.at(f);
            if self.stamp[y] == ep && self.tag[y] == 2 && self.hits[y] > 0 {
                nxj += 1;
                if self.hits[y] > gmax {
                    gmax = self.hits[y];
                }
            }
        }
        if a <= 1 {
            return 0.0;
        }
        let (af, bf_, tf) = (a as f64, b as f64, t as f64);
        let mut val = 2.0 / af + 2.0 / bf_ - 2.0 + (2.0 / bf_ + 1.0 / af) * tf;
        if gmax > 0 {
            val += (nxi + nxj) as f64 / ((gmax * b) as f64);
        }
        val
    }
}
