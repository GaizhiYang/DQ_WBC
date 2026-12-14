// Local mesh measurements and orthographic inspection. Coordinates are doubles.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
struct V {
  double x,y,z;
  double get(int k) const {return k==0?x:(k==1?y:z);}
  V operator+(V q)const{return {x+q.x,y+q.y,z+q.z};}
  V operator-(V q)const{return {x-q.x,y-q.y,z-q.z};}
  V operator*(double s)const{return {x*s,y*s,z*s};}
  double dot(V q)const{return x*q.x+y*q.y+z*q.z;}
  V cross(V q)const{return {y*q.z-z*q.y,z*q.x-x*q.z,x*q.y-y*q.x};}
  double sq()const{return dot(*this);}
};
V edge(V p,V a,V b) {
  V v=b-a;
  return a+v*clamp(v.dot(p-a)/max(1e-30,v.sq()),0.,1.);
}
struct Tri {
  V a,b,c;
  V near(V p)const{
    V n=(b-a).cross(c-a);
    if(n.sq()>1e-30 && n.dot((b-a).cross(p-a))>=0 && n.dot((c-b).cross(p-b))>=0 && n.dot((a-c).cross(p-c))>=0)
      return p-n*(n.dot(p-a)/n.sq());
    V x=edge(p,a,b),y=edge(p,b,c),z=edge(p,c,a);
    if((p-y).sq()<(p-x).sq())x=y;
    return (p-z).sq()<(p-x).sq()?z:x;
  }
};
struct Tree {
  double lo[3],hi[3];
  Tri *data;
  int size;
  Tree *left=nullptr,*right=nullptr;
  Tree(Tri *v,int n):data(v),size(n) {
    for(int k=0;k<3;k++){
      lo[k]=hi[k]=v->a.get(k);
      for(int i=0;i<n;i++)for(auto p:{v[i].a,v[i].b,v[i].c}){
        lo[k]=min(lo[k],p.get(k));hi[k]=max(hi[k],p.get(k));
      }
    }
    if(n<=8)return;
    int k=0;
    for(int j=1;j<3;j++)if(hi[j]-lo[j]>hi[k]-lo[k])k=j;
    nth_element(v,v+n/2,v+n,[k](const Tri& a,const Tri& b){return (a.a+a.b+a.c).get(k)<(b.a+b.b+b.c).get(k);});
    left=new Tree(v,n/2);right=new Tree(v+n/2,n-n/2);
  }
  ~Tree(){delete left;delete right;}
  double bound(V p)const{
    double r=0;
    for(int k=0;k<3;k++){double d=p.get(k)-clamp(p.get(k),lo[k],hi[k]);r+=d*d;}
    return r;
  }
  void query(V p,double &d,V &q)const{
    if(!left){for(int i=0;i<size;i++){V cur=data[i].near(p);double s=(cur-p).sq();if(s<d){d=s;q=cur;}}return;}
    auto a=left,b=right;
    if(a->bound(p)>b->bound(p))swap(a,b);
    if(a->bound(p)<d)a->query(p,d,q);
    if(b->bound(p)<d)b->query(p,d,q);
  }
};
extern "C" void nearest(Tri *t,int n,const V *p,int m,V *out){
  Tree tree(t,n);
  for(int i=0;i<m;i++){double d=1e30;tree.query(p[i],d,out[i]);}
}
// Render the indexed triangles with their own UV coordinates and an orthographic depth buffer.
extern "C" void render(const Tri *t,const double *uv,int count,const unsigned char *tex,int w,int h,
                       unsigned char *out,int s) {
  vector<double> depth(s*s,-1e20);
  for(int i=0;i<count;i++){
    V a=t[i].a,b=t[i].b,c=t[i].c,u=b-a,v=c-a;
    V normal=u.cross(v);double det=normal.z;
    if(abs(det)<1e-9)continue;
    normal=normal*((det>0?1.:-1.)/sqrt(normal.sq()));
    double light=0.66+0.45*max(0.,normal.dot({-.36,-.60,.71}));
    int lx=max(0,(int)ceil(min({a.x,b.x,c.x}))),rx=min(s-1,(int)floor(max({a.x,b.x,c.x})));
    int ly=max(0,(int)ceil(min({a.y,b.y,c.y}))),ry=min(s-1,(int)floor(max({a.y,b.y,c.y})));
    for(int y=ly;y<=ry;y++)for(int x=lx;x<=rx;x++){
      double m=((x-a.x)*v.y-(y-a.y)*v.x)/det,n=((y-a.y)*u.x-(x-a.x)*u.y)/det,l=1-m-n;
      if(m<0||n<0||l<0)continue;
      int j=y*s+x;
      double z=a.z+m*u.z+n*v.z;
      if(z<=depth[j])continue;
      depth[j]=z;
      const double *r=uv+6*i;
      int tx=clamp(int((r[0]*l+r[2]*m+r[4]*n)*w),0,w-1);
      int ty=clamp(int((1-r[1]*l-r[3]*m-r[5]*n)*h),0,h-1);
      for(int k=0;k<3;k++)out[3*j+k]=min(255.,light*tex[3*(ty*w+tx)+k]);
    }
  }
}
